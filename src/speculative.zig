//! Lossless Speculative Decoding Subsystem for muse-spark-metal (Phase 4 L5-L6).
//!
//! Implements three complementary 100% mathematically lossless drafters:
//!   1. `DFlash2` (`Muse-Spark-Open-DFlash2`): 5-layer Qwen3 non-causal block-diffusion
//!      draft + 2-tap `GroupedDynamicCausalConv` + rank-256 `CandidateSelector` (block=8 -> 7 drafts).
//!   2. `DSpark` (`Muse-Spark-Open-DSpark`): 5-layer Muse-Spark causal draft + rank-512
//!      `VanillaMarkov` sequential head (`block=7`, `sample_from_anchor=true` -> 7 drafts).
//!   3. `PLD` (Prompt Lookup Decoding): O(1) n-gram hash table matcher over prompt + generated
//!      context (standalone or zero-cost hybrid fast-path alongside DFlash2 / DSpark).
//!
//! Verification uses exact target block forward (`B = 1 + K`) with:
//!   - Greedy (`T <= 0`): 100% bitwise identical token stream to `spec = off`.
//!   - Stochastic (`T > 0`): exact Leviathan/Chen rejection sampling + residual resampling.

const std = @import("std");
pub const constants = @import("constants.zig");
pub const tiger = @import("tiger.zig");
pub const metal = @import("metal.zig");
pub const rdma_mod = @import("rdma.zig");
pub const arena_mod = @import("arena.zig");
pub const st_mod = @import("safetensors.zig");
pub const weights_mod = @import("weights.zig");
pub const kernels_mod = @import("kernels.zig");
pub const spec_tree = @import("spec_tree.zig");
pub const MAX_DRAFT_SLOTS: usize = 4;

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;

const Timespec = extern struct { tv_sec: isize, tv_nsec: isize };
extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;
fn draftNowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(6, &ts); // CLOCK_MONOTONIC on macOS
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

pub const MAX_DRAFT_TOKENS: usize = 7;
pub const MAX_VERIFY_B: usize = 1 + MAX_DRAFT_TOKENS; // 8
pub const MAX_DRAFT_BATCH: usize = MAX_DRAFT_SLOTS * DFLASH2_BLOCK_SIZE; // 32 (4 slots x 8)
pub const MAX_DRAFT_PRED_BATCH: usize = MAX_DRAFT_SLOTS * MAX_DRAFT_TOKENS; // 28 (4 slots x 7)
pub const NUM_TAP_LAYERS: usize = 5;
pub const DRAFT_NUM_LAYERS: usize = 5;
pub const DRAFT_SWA_WINDOW: usize = 2048;
pub const DRAFT_KV_CAPACITY: usize = 2560; // 2048 + 512 slack

// DFlash2 exact constants (`Muse-Spark-Open-DFlash2/config.json`)
pub const DFLASH2_DEFAULT_DIR: []const u8 = "models/Muse-Spark-Open-DFlash2";
pub const DFLASH2_TAP_LAYERS: [NUM_TAP_LAYERS]usize = .{ 1, 16, 30, 44, 59 };
pub const DFLASH2_BLOCK_SIZE: usize = 8; // [anchor, MASK x 7] -> predict from slots 1..7
pub const DFLASH2_MASK_TOKEN_ID: u32 = 200002;
pub const DFLASH2_Q_HEADS: u32 = 64; // 32 per rank
pub const DFLASH2_KV_HEADS: u32 = 8; // 4 per rank
pub const DFLASH2_HEAD_DIM: u32 = 128;
pub const DFLASH2_INTERMEDIATE: u32 = 28672; // 14336 per rank
pub const DFLASH2_CONV_GROUP_SIZE: u32 = 16;
pub const DFLASH2_CONV_NUM_GROUPS: u32 = constants.HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE; // 512
pub const DFLASH2_CONV_PROJ_DIM: u32 = 2 * 2 * DFLASH2_CONV_NUM_GROUPS; // 2048
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;

// DSpark exact constants (`Muse-Spark-Open-DSpark/config.json`)
pub const DSPARK_DEFAULT_DIR: []const u8 = "models/Muse-Spark-Open-DSpark";
pub const DSPARK_TAP_LAYERS: [NUM_TAP_LAYERS]usize = .{ 13, 29, 45, 57, 61 };
pub const DSPARK_BLOCK_SIZE: usize = 7; // [anchor, MASK x 6] -> sample_from_anchor=true -> slots 0..6
pub const DSPARK_MASK_TOKEN_ID: u32 = 200018;
pub const DSPARK_Q_HEADS: u32 = 128; // 64 per rank
pub const DSPARK_KV_HEADS: u32 = 16; // 8 per rank
pub const DSPARK_HEAD_DIM: u32 = 64;
pub const DSPARK_INTERMEDIATE: u32 = 16384; // 8192 per rank
pub const DSPARK_MARKOV_RANK: u32 = 512;

pub const DraftMode = enum {
    bf16,
    fp8,
    nvfp4,

    pub fn parse(s: []const u8) !DraftMode {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8")) return .fp8;
        if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
        return error.InvalidDraftMode;
    }
};

/// Adaptive-K early-exit predicate (Phase 6 Lever P6-L7b):
/// Always keeps at least 1 draft token (`slot == 0`), and truncates doomed low-confidence tails
/// before target verification while preserving 100% lossless greedy/rejection verification.
pub fn adaptiveKShouldStop(slot: usize, slot_conf: f64, cum_conf: f64) bool {
    if (slot == 0) return false;
    return (slot_conf < 0.25) or (cum_conf < 0.08);
}

/// Phase 14 Lever P14-L3: Calibrated c4 batched adaptive-K early-exit predicate.
/// Truncates doomed high-entropy tails in concurrent c4 batches (keeping >= 2 draft tokens on
/// moderate confidence and >= 1 always) to minimize unique active MoE experts per verify cycle.
pub fn batchedAdaptiveKShouldStop(slot: usize, slot_conf: f64, cum_conf: f64) bool {
    if (slot == 0) return false;
    return (slot_conf < 0.25) or (cum_conf < 0.14);
}

pub const SpecMode = enum {
    off,
    pld,
    dflash2,
    dspark,
    auto,

    pub fn parse(s: []const u8) !SpecMode {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "pld")) return .pld;
        if (std.mem.eql(u8, s, "dflash2") or std.mem.eql(u8, s, "dflash")) return .dflash2;
        if (std.mem.eql(u8, s, "dspark")) return .dspark;
        if (std.mem.eql(u8, s, "auto")) return .auto;
        return error.InvalidSpecMode;
    }
};

pub const SpecStats = struct {
    cycles: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    emitted_tokens: u64 = 0,
    pld_cycles: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,

    pub fn reset(self: *SpecStats) void {
        self.* = .{};
    }

    pub fn accLen(self: *const SpecStats) f64 {
        if (self.cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.emitted_tokens)) / @as(f64, @floatFromInt(self.cycles));
    }

    pub fn acceptPct(self: *const SpecStats) f64 {
        if (self.proposed_tokens == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.proposed_tokens));
    }
};

// ============================================================================
// Metal 4.1 Parameter Structs (Exact ABI Match to metal/kernels_draft.metal)
// ============================================================================

pub const TapCopyParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    num_slots: u32 = NUM_TAP_LAYERS,
    slot_idx: u32,
};

pub const DraftEmbedParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftConvParams = extern struct {
    B: u32,
    H: u32 = constants.HIDDEN_SIZE,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    group_size: u32 = DFLASH2_CONV_GROUP_SIZE,
    num_groups: u32 = DFLASH2_CONV_NUM_GROUPS,
    side: u32 = 0,
    has_norm: u32 = 1,
    eps: f32 = constants.RMS_NORM_EPS,
};

pub const DraftRmsAddParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    has_res: u32 = 1,
    eps: f32 = constants.RMS_NORM_EPS,
};

pub const DraftQkRopeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32,
    pos_offset: u32,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    mode: u32, // 0 = ctx KV write, 1 = block Q+K in-place
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = 1.0,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftAttnParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32,
    ctx_len: u32,
    window_size: u32 = DRAFT_SWA_WINDOW,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    is_causal: u32 = 0,
    attn_scale: f32,
    rms_eps: f32 = constants.RMS_NORM_EPS,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftSwigluParams = extern struct {
    total_elems: u32,
    _p0: u32 = 0,
    _p1: u32 = 0,
    _p2: u32 = 0,
};

pub const DraftMarkovParams = extern struct {
    V_local: u32,
    rank: u32 = DSPARK_MARKOV_RANK,
    output_multiplier: f32 = constants.OUTPUT_MULTIPLIER,
    softcap: f32 = constants.FINAL_LOGIT_SOFTCAP,
};

pub const DraftFusedSwigluParams = extern struct {
    B: u32,
    N: u32,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftStackedCtxParams = extern struct {
    B: u32,
    HK: u32,
    num_layers: u32 = DRAFT_NUM_LAYERS,
    pos_offset: u32,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    eps: f32 = constants.RMS_NORM_EPS,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    layer_idx: u32, // matches _pad in Metal shader
};

pub const DraftKvPageCopyParams = extern struct {
    HK: u32,
    ring_cap: u32 = DRAFT_KV_CAPACITY,
    ring_pos: u32,
    draft_page_id: u32,
    direction: u32, // 0 = ring -> pool (save), 1 = pool -> ring (restore)
    _p0: u32 = 0,
    _p1: u32 = 0,
    _p2: u32 = 0,
};

// Phase 8 Lever P8-L1: Batched multi-slot DFlash2 ABI structs (exact match to kernels_draft.metal)
pub const DraftBatchedQkRopeParams = extern struct {
    num_blocks: u32,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    HQ: u32,
    HK: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _p0: u32 = 0,
    _p1: u32 = 0,
    ctx_lens: [4]u32 = @splat(0),
};

pub const DraftBatchedAttnParams = extern struct {
    num_blocks: u32,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    HQ: u32,
    HK: u32,
    window_size: u32 = DRAFT_SWA_WINDOW,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    attn_scale: f32,
    _p0: u32 = 0,
    slot_ids: [4]u32 = @splat(0),
    ctx_lens: [4]u32 = @splat(0),
};

pub const DraftGatherPredParams = extern struct {
    num_blocks: u32,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    K: u32,
    H: u32 = constants.HIDDEN_SIZE,
};

pub const DraftBatchedScatterCtxParams = extern struct {
    B: u32,
    HK: u32,
    num_layers: u32 = DRAFT_NUM_LAYERS,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    layer_idx: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _p0: u32 = 0,
    row_slots: [32]u32 = @splat(0),
    row_pos: [32]u32 = @splat(0),
};

pub const DraftAttnNaxParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = DFLASH2_HEAD_DIM,
    ctx_len: u32,
    window_size: u32 = DRAFT_SWA_WINDOW,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    num_splits: u32,
    attn_scale: f32,
    _p0: u32 = 0,
    _p1: u32 = 0,
    _p2: u32 = 0,
};

pub const DraftGatherTapParams = extern struct {
    B: u32,
    row_elems: u32 = NUM_TAP_LAYERS * constants.HIDDEN_SIZE,
    _p0: u32 = 0,
    _p1: u32 = 0,
    src_rows: [32]u32 = @splat(0),
};

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// ============================================================================
// DraftKernelSet — Pipelines for metal/kernels_draft.metal
// ============================================================================

pub const DraftKernelSet = struct {
    copy_f32_to_bf16_concat_slot: metal.Pipeline,
    draft_embed_raw_bf16: metal.Pipeline,
    draft_embed_raw_f32_pre_norm: metal.Pipeline,
    draft_grouped_conv_prepare: metal.Pipeline,
    draft_grouped_conv_finish_add_norm: metal.Pipeline,
    draft_rms_norm_add_bf16: metal.Pipeline,
    draft_qwen3_qk_norm_rope_d128: metal.Pipeline,
    draft_qwen3_attn_d128: metal.Pipeline,
    draft_swiglu_bf16: metal.Pipeline,
    draft_dspark_qk_norm_rope_d64: metal.Pipeline,
    draft_dspark_attn_d64_gate: metal.Pipeline,
    draft_markov_bias_add: metal.Pipeline,
    // Phase 7 fused & RadixDraftCache pipelines
    draft_split_qkv_qk_norm_rope_d128: metal.Pipeline,
    draft_swiglu_fused_bf16: metal.Pipeline,
    draft_scatter_stacked_ctx_kv_layer_d128: metal.Pipeline,
    draft_kv_copy_page: metal.Pipeline,
    // Phase 8 P8-L1 batched multi-slot DFlash2 pipelines
    draft_split_qkv_qk_norm_rope_d128_batched: metal.Pipeline,
    draft_qwen3_attn_d128_batched: metal.Pipeline,
    draft_gather_pred_rows_bf16: metal.Pipeline,
    draft_gather_tap_rows_bf16: metal.Pipeline,
    draft_scatter_stacked_ctx_kv_layer_d128_batched: metal.Pipeline,
    // Phase 17 Lever P17-L2a: NAX Tensor-Core split-K DFlash2 attention (2.40x c1, 3.02x c4!)
    draft_qwen3_attn_d128_nax_splitk: metal.Pipeline,
    draft_qwen3_attn_d128_batched_nax_splitk: metal.Pipeline,
    draft_qwen3_attn_d128_nax_reduce: metal.Pipeline,
    at: metal.ArgTable,

    pub fn init(ctx: *metal.Context) !DraftKernelSet {
        const at = try ctx.argTable(12);
        errdefer at.deinit();

        const p0 = try ctx.pipeline("copy_f32_to_bf16_concat_slot");
        errdefer p0.deinit();
        const p1 = try ctx.pipeline("draft_embed_raw_bf16");
        errdefer p1.deinit();
        const p1b = try ctx.pipeline("draft_embed_raw_f32_pre_norm");
        errdefer p1b.deinit();
        const p2 = try ctx.pipeline("draft_grouped_conv_prepare");
        errdefer p2.deinit();
        const p3 = try ctx.pipeline("draft_grouped_conv_finish_add_norm");
        errdefer p3.deinit();
        const p4 = try ctx.pipeline("draft_rms_norm_add_bf16");
        errdefer p4.deinit();
        const p5 = try ctx.pipeline("draft_qwen3_qk_norm_rope_d128");
        errdefer p5.deinit();
        const p6 = try ctx.pipeline("draft_qwen3_attn_d128");
        errdefer p6.deinit();
        const p7 = try ctx.pipeline("draft_swiglu_bf16");
        errdefer p7.deinit();
        const p8 = try ctx.pipeline("draft_dspark_qk_norm_rope_d64");
        errdefer p8.deinit();
        const p9 = try ctx.pipeline("draft_dspark_attn_d64_gate");
        errdefer p9.deinit();
        const p10 = try ctx.pipeline("draft_markov_bias_add");
        errdefer p10.deinit();
        const p11 = try ctx.pipeline("draft_split_qkv_qk_norm_rope_d128");
        errdefer p11.deinit();
        const p12 = try ctx.pipeline("draft_swiglu_fused_bf16");
        errdefer p12.deinit();
        const p13 = try ctx.pipeline("draft_scatter_stacked_ctx_kv_layer_d128");
        errdefer p13.deinit();
        const p14 = try ctx.pipeline("draft_kv_copy_page");
        errdefer p14.deinit();
        const p15 = try ctx.pipeline("draft_split_qkv_qk_norm_rope_d128_batched");
        errdefer p15.deinit();
        const p16 = try ctx.pipeline("draft_qwen3_attn_d128_batched");
        errdefer p16.deinit();
        const p17 = try ctx.pipeline("draft_gather_pred_rows_bf16");
        errdefer p17.deinit();
        const p18 = try ctx.pipeline("draft_gather_tap_rows_bf16");
        errdefer p18.deinit();
        const p19 = try ctx.pipeline("draft_scatter_stacked_ctx_kv_layer_d128_batched");
        errdefer p19.deinit();
        const p20 = try ctx.pipeline("draft_qwen3_attn_d128_nax_splitk");
        errdefer p20.deinit();
        const p21 = try ctx.pipeline("draft_qwen3_attn_d128_batched_nax_splitk");
        errdefer p21.deinit();
        const p22 = try ctx.pipeline("draft_qwen3_attn_d128_nax_reduce");
        errdefer p22.deinit();

        return .{
            .copy_f32_to_bf16_concat_slot = p0,
            .draft_embed_raw_bf16 = p1,
            .draft_embed_raw_f32_pre_norm = p1b,
            .draft_grouped_conv_prepare = p2,
            .draft_grouped_conv_finish_add_norm = p3,
            .draft_rms_norm_add_bf16 = p4,
            .draft_qwen3_qk_norm_rope_d128 = p5,
            .draft_qwen3_attn_d128 = p6,
            .draft_swiglu_bf16 = p7,
            .draft_dspark_qk_norm_rope_d64 = p8,
            .draft_dspark_attn_d64_gate = p9,
            .draft_markov_bias_add = p10,
            .draft_split_qkv_qk_norm_rope_d128 = p11,
            .draft_swiglu_fused_bf16 = p12,
            .draft_scatter_stacked_ctx_kv_layer_d128 = p13,
            .draft_kv_copy_page = p14,
            .draft_split_qkv_qk_norm_rope_d128_batched = p15,
            .draft_qwen3_attn_d128_batched = p16,
            .draft_gather_pred_rows_bf16 = p17,
            .draft_gather_tap_rows_bf16 = p18,
            .draft_scatter_stacked_ctx_kv_layer_d128_batched = p19,
            .draft_qwen3_attn_d128_nax_splitk = p20,
            .draft_qwen3_attn_d128_batched_nax_splitk = p21,
            .draft_qwen3_attn_d128_nax_reduce = p22,
            .at = at,
        };
    }

    pub fn deinit(self: *DraftKernelSet) void {
        self.copy_f32_to_bf16_concat_slot.deinit();
        self.draft_embed_raw_bf16.deinit();
        self.draft_embed_raw_f32_pre_norm.deinit();
        self.draft_grouped_conv_prepare.deinit();
        self.draft_grouped_conv_finish_add_norm.deinit();
        self.draft_rms_norm_add_bf16.deinit();
        self.draft_qwen3_qk_norm_rope_d128.deinit();
        self.draft_qwen3_attn_d128.deinit();
        self.draft_swiglu_bf16.deinit();
        self.draft_dspark_qk_norm_rope_d64.deinit();
        self.draft_dspark_attn_d64_gate.deinit();
        self.draft_markov_bias_add.deinit();
        self.draft_split_qkv_qk_norm_rope_d128.deinit();
        self.draft_swiglu_fused_bf16.deinit();
        self.draft_scatter_stacked_ctx_kv_layer_d128.deinit();
        self.draft_kv_copy_page.deinit();
        self.draft_split_qkv_qk_norm_rope_d128_batched.deinit();
        self.draft_qwen3_attn_d128_batched.deinit();
        self.draft_gather_pred_rows_bf16.deinit();
        self.draft_gather_tap_rows_bf16.deinit();
        self.draft_scatter_stacked_ctx_kv_layer_d128_batched.deinit();
        self.draft_qwen3_attn_d128_nax_splitk.deinit();
        self.draft_qwen3_attn_d128_batched_nax_splitk.deinit();
        self.draft_qwen3_attn_d128_nax_reduce.deinit();
        self.at.deinit();
    }

    pub fn dispatchTapCopy(self: *const DraftKernelSet, ctx: *metal.Context, h_f32: u64, tap_buf: u64, B: u32, slot_idx: u32) void {
        const params = TapCopyParams{ .B = B, .slot_idx = slot_idx };
        const pa = ctx.pushConstants(TapCopyParams, &params);
        self.at.setAddr(0, h_f32);
        self.at.setAddr(1, tap_buf);
        self.at.setAddr(2, pa);
        ctx.setPipeline(self.copy_f32_to_bf16_concat_slot);
        ctx.setArgTable(self.at);
        const total_v4: u32 = B * @as(u32, @intCast(constants.HIDDEN_SIZE / 4));
        ctx.dispatchTg(ceilDiv(total_v4, 256), 1, 1, 256, 1, 1);
    }

    pub fn dispatchEmbedRaw(self: *const DraftKernelSet, ctx: *metal.Context, tok_ids: u64, embed_tbl: u64, out: u64, B: u32) void {
        const params = DraftEmbedParams{ .B = B };
        const pa = ctx.pushConstants(DraftEmbedParams, &params);
        self.at.setAddr(0, tok_ids);
        self.at.setAddr(1, embed_tbl);
        self.at.setAddr(2, out);
        self.at.setAddr(3, pa);
        ctx.setPipeline(self.draft_embed_raw_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchEmbedRawF32PreNorm(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        tok_ids: u64,
        embed_tbl: u64,
        norm_w: u64,
        stream_out: u64,
        normed_out: u64,
        B: u32,
    ) void {
        const params = DraftRmsAddParams{ .B = B, .has_res = 0 };
        const pa = ctx.pushConstants(DraftRmsAddParams, &params);
        self.at.setAddr(0, tok_ids);
        self.at.setAddr(1, embed_tbl);
        self.at.setAddr(2, norm_w);
        self.at.setAddr(3, stream_out);
        self.at.setAddr(4, normed_out);
        self.at.setAddr(5, pa);
        ctx.setPipeline(self.draft_embed_raw_f32_pre_norm);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchConvPrepare(self: *const DraftKernelSet, ctx: *metal.Context, x: u64, proj: u64, base_k: u64, out: u64, B: u32) void {
        const params = DraftConvParams{ .B = B, .side = 0, .has_norm = 0 };
        const pa = ctx.pushConstants(DraftConvParams, &params);
        self.at.setAddr(0, x);
        self.at.setAddr(1, proj);
        self.at.setAddr(2, base_k);
        self.at.setAddr(3, out);
        self.at.setAddr(4, pa);
        ctx.setPipeline(self.draft_grouped_conv_prepare);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchConvFinishAddNorm(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        x: u64,
        proj: u64,
        base_k: u64,
        res_in: u64,
        norm_w: u64,
        res_out: u64,
        normed_out: u64,
        B: u32,
        has_norm: bool,
    ) void {
        const params = DraftConvParams{ .B = B, .side = 1, .has_norm = if (has_norm) 1 else 0 };
        const pa = ctx.pushConstants(DraftConvParams, &params);
        self.at.setAddr(0, x);
        self.at.setAddr(1, proj);
        self.at.setAddr(2, base_k);
        self.at.setAddr(3, res_in);
        self.at.setAddr(4, norm_w);
        self.at.setAddr(5, res_out);
        self.at.setAddr(6, normed_out);
        self.at.setAddr(7, pa);
        ctx.setPipeline(self.draft_grouped_conv_finish_add_norm);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormAdd(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        x: u64,
        res_in: u64,
        norm_w: u64,
        res_out: u64,
        normed_out: u64,
        B: u32,
        has_res: bool,
    ) void {
        const params = DraftRmsAddParams{ .B = B, .has_res = if (has_res) 1 else 0 };
        const pa = ctx.pushConstants(DraftRmsAddParams, &params);
        self.at.setAddr(0, x);
        self.at.setAddr(1, res_in);
        self.at.setAddr(2, norm_w);
        self.at.setAddr(3, res_out);
        self.at.setAddr(4, normed_out);
        self.at.setAddr(5, pa);
        ctx.setPipeline(self.draft_rms_norm_add_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchQwen3QkRope(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_buf: u64,
        v_in: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        k_cache: u64,
        v_cache: u64,
        params: DraftQkRopeParams,
    ) void {
        const pa = ctx.pushConstants(DraftQkRopeParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_buf);
        self.at.setAddr(2, v_in);
        self.at.setAddr(3, q_norm_w);
        self.at.setAddr(4, k_norm_w);
        self.at.setAddr(5, k_cache);
        self.at.setAddr(6, v_cache);
        self.at.setAddr(7, pa);
        ctx.setPipeline(self.draft_qwen3_qk_norm_rope_d128);
        ctx.setArgTable(self.at);
        const hpt = if (params.mode == 0) (2 * params.HK) else (params.HQ + params.HK);
        ctx.dispatchTg(ceilDiv(params.B * hpt, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchQwen3Attn(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_cache: u64,
        v_cache: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        params: DraftAttnParams,
    ) void {
        const pa = ctx.pushConstants(DraftAttnParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_cache);
        self.at.setAddr(2, v_cache);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, out);
        self.at.setAddr(6, pa);
        ctx.setPipeline(self.draft_qwen3_attn_d128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HQ, params.B, 1, 256, 1, 1);
    }

    pub fn dispatchSwiglu(self: *const DraftKernelSet, ctx: *metal.Context, gate: u64, up: u64, out: u64, total: u32) void {
        const params = DraftSwigluParams{ .total_elems = total };
        const pa = ctx.pushConstants(DraftSwigluParams, &params);
        self.at.setAddr(0, gate);
        self.at.setAddr(1, up);
        self.at.setAddr(2, out);
        self.at.setAddr(3, pa);
        ctx.setPipeline(self.draft_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(total, 256), 1, 1, 256, 1, 1);
    }

    pub fn dispatchDSparkQkRope(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_buf: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        params: DraftQkRopeParams,
    ) void {
        const pa = ctx.pushConstants(DraftQkRopeParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_buf);
        self.at.setAddr(2, v_in);
        self.at.setAddr(3, k_cache);
        self.at.setAddr(4, v_cache);
        self.at.setAddr(5, pa);
        ctx.setPipeline(self.draft_dspark_qk_norm_rope_d64);
        ctx.setArgTable(self.at);
        const hpt = if (params.mode == 0) (2 * params.HK) else (params.HQ + params.HK);
        ctx.dispatchTg(ceilDiv(params.B * hpt, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchDSparkAttnGate(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_cache: u64,
        v_cache: u64,
        k_blk: u64,
        v_blk: u64,
        gate_buf: u64,
        out: u64,
        params: DraftAttnParams,
    ) void {
        const pa = ctx.pushConstants(DraftAttnParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_cache);
        self.at.setAddr(2, v_cache);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, gate_buf);
        self.at.setAddr(6, out);
        self.at.setAddr(7, pa);
        ctx.setPipeline(self.draft_dspark_attn_d64_gate);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HQ, params.B, 1, 256, 1, 1);
    }

    pub fn dispatchMarkovBiasAdd(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        base_logits: u64,
        m_vec: u64,
        w2_local: u64,
        out_logits: u64,
        params: DraftMarkovParams,
    ) void {
        const pa = ctx.pushConstants(DraftMarkovParams, &params);
        self.at.setAddr(0, base_logits);
        self.at.setAddr(1, m_vec);
        self.at.setAddr(2, w2_local);
        self.at.setAddr(3, out_logits);
        self.at.setAddr(4, pa);
        ctx.setPipeline(self.draft_markov_bias_add);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 4), 1, 1, 128, 1, 1);
    }

    pub fn dispatchSplitQkvQkRope(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        qkv_packed: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        params: DraftQkRopeParams,
    ) void {
        const pa = ctx.pushConstants(DraftQkRopeParams, &params);
        self.at.setAddr(0, qkv_packed);
        self.at.setAddr(1, q_out);
        self.at.setAddr(2, k_out);
        self.at.setAddr(3, v_out);
        self.at.setAddr(4, q_norm_w);
        self.at.setAddr(5, k_norm_w);
        self.at.setAddr(6, pa);
        ctx.setPipeline(self.draft_split_qkv_qk_norm_rope_d128);
        ctx.setArgTable(self.at);
        const hpt = params.HQ + 2 * params.HK;
        ctx.dispatchTg(ceilDiv(params.B * hpt, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchSwigluFused(self: *const DraftKernelSet, ctx: *metal.Context, gate_up: u64, out: u64, B: u32, N: u32) void {
        const params = DraftFusedSwigluParams{ .B = B, .N = N };
        const pa = ctx.pushConstants(DraftFusedSwigluParams, &params);
        self.at.setAddr(0, gate_up);
        self.at.setAddr(1, out);
        self.at.setAddr(2, pa);
        ctx.setPipeline(self.draft_swiglu_fused_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(B * N, 256), 1, 1, 256, 1, 1);
    }

    pub fn dispatchScatterStackedCtxKvLayer(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        stacked_kv: u64,
        k_norm_w: u64,
        k_cache: u64,
        v_cache: u64,
        params: DraftStackedCtxParams,
    ) void {
        const pa = ctx.pushConstants(DraftStackedCtxParams, &params);
        self.at.setAddr(0, stacked_kv);
        self.at.setAddr(1, k_norm_w);
        self.at.setAddr(2, k_cache);
        self.at.setAddr(3, v_cache);
        self.at.setAddr(4, pa);
        ctx.setPipeline(self.draft_scatter_stacked_ctx_kv_layer_d128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B * 2 * params.HK, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchKvCopyPage(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        ring_k: u64,
        ring_v: u64,
        pool_k: u64,
        pool_v: u64,
        params: DraftKvPageCopyParams,
    ) void {
        const pa = ctx.pushConstants(DraftKvPageCopyParams, &params);
        self.at.setAddr(0, ring_k);
        self.at.setAddr(1, ring_v);
        self.at.setAddr(2, pool_k);
        self.at.setAddr(3, pool_v);
        self.at.setAddr(4, pa);
        ctx.setPipeline(self.draft_kv_copy_page);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HK, 1, 1, 256, 1, 1);
    }

    pub fn dispatchSplitQkvQkRopeBatched(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        qkv_packed: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        params: DraftBatchedQkRopeParams,
    ) void {
        const pa = ctx.pushConstants(DraftBatchedQkRopeParams, &params);
        self.at.setAddr(0, qkv_packed);
        self.at.setAddr(1, q_out);
        self.at.setAddr(2, k_out);
        self.at.setAddr(3, v_out);
        self.at.setAddr(4, q_norm_w);
        self.at.setAddr(5, k_norm_w);
        self.at.setAddr(6, pa);
        ctx.setPipeline(self.draft_split_qkv_qk_norm_rope_d128_batched);
        ctx.setArgTable(self.at);
        const hpt = params.HQ + 2 * params.HK;
        ctx.dispatchTg(ceilDiv(params.num_blocks * params.block_size * hpt, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchQwen3AttnBatched(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_cache_base: u64,
        v_cache_base: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        params: DraftBatchedAttnParams,
    ) void {
        const pa = ctx.pushConstants(DraftBatchedAttnParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_cache_base);
        self.at.setAddr(2, v_cache_base);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, out);
        self.at.setAddr(6, pa);
        ctx.setPipeline(self.draft_qwen3_attn_d128_batched);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HQ, params.num_blocks * params.block_size, 1, 256, 1, 1);
    }

    pub fn dispatchQwen3AttnNax(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_cache: u64,
        v_cache: u64,
        k_blk: u64,
        v_blk: u64,
        part_o: u64,
        part_ml: u64,
        out: u64,
        params: DraftAttnNaxParams,
    ) void {
        const pa = ctx.pushConstants(DraftAttnNaxParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_cache);
        self.at.setAddr(2, v_cache);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, part_o);
        self.at.setAddr(6, part_ml);
        self.at.setAddr(7, pa);
        ctx.setPipeline(self.draft_qwen3_attn_d128_nax_splitk);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HK, ceilDiv(params.B, 2), params.num_splits, 128, 1, 1);
        ctx.barrier();
        self.at.setAddr(0, part_o);
        self.at.setAddr(1, part_ml);
        self.at.setAddr(2, out);
        self.at.setAddr(3, pa);
        ctx.setPipeline(self.draft_qwen3_attn_d128_nax_reduce);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HQ, params.B, 1, 32, 1, 1);
    }

    pub fn dispatchQwen3AttnBatchedNax(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q_buf: u64,
        k_cache_base: u64,
        v_cache_base: u64,
        k_blk: u64,
        v_blk: u64,
        part_o: u64,
        part_ml: u64,
        out: u64,
        params_in: DraftBatchedAttnParams,
        num_splits: u32,
    ) void {
        var params = params_in;
        params._p0 = num_splits;
        const pa = ctx.pushConstants(DraftBatchedAttnParams, &params);
        self.at.setAddr(0, q_buf);
        self.at.setAddr(1, k_cache_base);
        self.at.setAddr(2, v_cache_base);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, part_o);
        self.at.setAddr(6, part_ml);
        self.at.setAddr(7, pa);
        ctx.setPipeline(self.draft_qwen3_attn_d128_batched_nax_splitk);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HK, params.num_blocks * ceilDiv(params.block_size, 2), num_splits, 128, 1, 1);
        ctx.barrier();
        const red_p = DraftAttnNaxParams{
            .B = params.num_blocks * params.block_size,
            .HQ = params.HQ,
            .HK = params.HK,
            .ctx_len = 0,
            .num_splits = num_splits,
            .attn_scale = params.attn_scale,
        };
        const rpa = ctx.pushConstants(DraftAttnNaxParams, &red_p);
        self.at.setAddr(0, part_o);
        self.at.setAddr(1, part_ml);
        self.at.setAddr(2, out);
        self.at.setAddr(3, rpa);
        ctx.setPipeline(self.draft_qwen3_attn_d128_nax_reduce);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HQ, params.num_blocks * params.block_size, 1, 32, 1, 1);
    }

    pub fn dispatchGatherPredRows(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        src: u64,
        dst: u64,
        params: DraftGatherPredParams,
    ) void {
        const pa = ctx.pushConstants(DraftGatherPredParams, &params);
        self.at.setAddr(0, src);
        self.at.setAddr(1, dst);
        self.at.setAddr(2, pa);
        ctx.setPipeline(self.draft_gather_pred_rows_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.num_blocks * params.K, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchGatherTapRows(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        src: u64,
        dst: u64,
        params: DraftGatherTapParams,
    ) void {
        const pa = ctx.pushConstants(DraftGatherTapParams, &params);
        self.at.setAddr(0, src);
        self.at.setAddr(1, dst);
        self.at.setAddr(2, pa);
        ctx.setPipeline(self.draft_gather_tap_rows_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchScatterStackedCtxKvLayerBatched(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        stacked_kv: u64,
        k_norm_w: u64,
        k_cache_base: u64,
        v_cache_base: u64,
        params: DraftBatchedScatterCtxParams,
    ) void {
        const pa = ctx.pushConstants(DraftBatchedScatterCtxParams, &params);
        self.at.setAddr(0, stacked_kv);
        self.at.setAddr(1, k_norm_w);
        self.at.setAddr(2, k_cache_base);
        self.at.setAddr(3, v_cache_base);
        self.at.setAddr(4, pa);
        ctx.setPipeline(self.draft_scatter_stacked_ctx_kv_layer_d128_batched);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B * 2 * params.HK, 8), 1, 1, 256, 1, 1);
    }
};

// ============================================================================
// O(1) Prompt Lookup Decoding (PLD) N-Gram Hash Matcher (n = 5, 4, 3)
// ============================================================================

pub const PldMatcher = struct {
    const TABLE_BITS: u6 = 16;
    const TABLE_SIZE: usize = 1 << TABLE_BITS; // 65536 slots = 256 KB
    const TABLE_MASK: usize = TABLE_SIZE - 1;
    const EMPTY: u32 = 0xFFFF_FFFF;

    allocator: Allocator,
    history: std.ArrayList(u32) = .empty,
    /// Maps hash of n-gram ending at position `pos` -> most recent `pos`
    tab4: []u32,
    tab3: []u32,
    tab6: []u32,
    tab8: []u32,

    pub fn init(allocator: Allocator) !PldMatcher {
        const t4 = try allocator.alloc(u32, TABLE_SIZE);
        errdefer allocator.free(t4);
        const t3 = try allocator.alloc(u32, TABLE_SIZE);
        errdefer allocator.free(t3);
        const t6 = try allocator.alloc(u32, TABLE_SIZE);
        errdefer allocator.free(t6);
        const t8 = try allocator.alloc(u32, TABLE_SIZE);
        errdefer allocator.free(t8);
        @memset(t4, EMPTY);
        @memset(t3, EMPTY);
        @memset(t6, EMPTY);
        @memset(t8, EMPTY);
        return .{ .allocator = allocator, .tab4 = t4, .tab3 = t3, .tab6 = t6, .tab8 = t8 };
    }

    pub fn deinit(self: *PldMatcher) void {
        self.history.deinit(self.allocator);
        self.allocator.free(self.tab4);
        self.allocator.free(self.tab3);
        self.allocator.free(self.tab6);
        self.allocator.free(self.tab8);
    }

    pub fn reset(self: *PldMatcher) void {
        self.history.clearRetainingCapacity();
        @memset(self.tab4, EMPTY);
        @memset(self.tab3, EMPTY);
        @memset(self.tab6, EMPTY);
        @memset(self.tab8, EMPTY);
    }

    inline fn hashSlice(s: []const u32) usize {
        var h: u64 = 0x517cc1b727220a95;
        for (s) |v| {
            h ^= @as(u64, v) *% 0x9E3779B97F4A7C15;
            h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        }
        return @intCast((h ^ (h >> 32)) & TABLE_MASK);
    }

    inline fn hash3(a: u32, b: u32, c: u32) usize {
        var h: u64 = @as(u64, a) *% 0x9E3779B97F4A7C15;
        h ^= @as(u64, b) *% 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        h ^= @as(u64, c) *% 0xD6E8FEB86659FD93;
        return @intCast((h ^ (h >> 32)) & TABLE_MASK);
    }

    inline fn hash4(a: u32, b: u32, c: u32, d: u32) usize {
        var h: u64 = @as(u64, a) *% 0x9E3779B97F4A7C15;
        h ^= @as(u64, b) *% 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        h ^= @as(u64, c) *% 0xD6E8FEB86659FD93;
        h = (h ^ (h >> 29)) *% 0x9E3779B97F4A7C15;
        h ^= @as(u64, d) *% 0xBF58476D1CE4E5B9;
        return @intCast((h ^ (h >> 32)) & TABLE_MASK);
    }

    pub fn appendTokens(self: *PldMatcher, toks: []const u32) !void {
        const old_len = self.history.items.len;
        try self.history.appendSlice(self.allocator, toks);
        const h = self.history.items;
        var pos: usize = old_len;
        while (pos < h.len) : (pos += 1) {
            if (pos >= 2) {
                self.tab3[hash3(h[pos - 2], h[pos - 1], h[pos])] = @intCast(pos);
            }
            if (pos >= 3) {
                self.tab4[hash4(h[pos - 3], h[pos - 2], h[pos - 1], h[pos])] = @intCast(pos);
            }
            if (pos >= 5) {
                self.tab6[hashSlice(h[pos - 5 .. pos + 1])] = @intCast(pos);
            }
            if (pos >= 7) {
                self.tab8[hashSlice(h[pos - 7 .. pos + 1])] = @intCast(pos);
            }
        }
    }

    /// Move 37 R2 High-Precision 6/8-Gram Hybrid Prompt-Lookup:
    /// Requires an exact 8-gram match first, or a 6-gram match, and caps `out.len` cleanly
    /// (tile-0 safe `k_cap <= 7` -> `B <= 8`) so prose never suffers false triggers while
    /// verbatim code / RAG / file-edit spans jump ahead of DFlash2 with zero GPU draft pass!
    pub fn proposeStrict68(self: *const PldMatcher, anchor_tok: u32, out: []u32) usize {
        const h = self.history.items;
        const max_k = out.len;
        if (max_k == 0 or h.len < 6) return 0;

        if (h.len >= 7) {
            var key8: [8]u32 = undefined;
            @memcpy(key8[0..7], h[h.len - 7 .. h.len]);
            key8[7] = anchor_tok;
            const slot = self.tab8[hashSlice(&key8)];
            if (slot != EMPTY and slot >= 7) {
                const idx: usize = slot;
                if (idx + 1 < h.len and std.mem.eql(u32, h[idx - 7 .. idx + 1], &key8)) {
                    const avail = @min(max_k, h.len - (idx + 1));
                    @memcpy(out[0..avail], h[idx + 1 .. idx + 1 + avail]);
                    return avail;
                }
            }
        }
        if (h.len >= 5) {
            var key6: [6]u32 = undefined;
            @memcpy(key6[0..5], h[h.len - 5 .. h.len]);
            key6[5] = anchor_tok;
            const slot = self.tab6[hashSlice(&key6)];
            if (slot != EMPTY and slot >= 5) {
                const idx: usize = slot;
                if (idx + 1 < h.len and std.mem.eql(u32, h[idx - 5 .. idx + 1], &key6)) {
                    const avail = @min(max_k, h.len - (idx + 1));
                    @memcpy(out[0..avail], h[idx + 1 .. idx + 1 + avail]);
                    return avail;
                }
            }
        }
        return 0;
    }

    /// Look up the longest recent exact match for the suffix ending at `history[len-1]`
    /// (with `anchor_tok` as the just-emitted token not yet indexed at the tail, or already appended).
    /// Returns number of proposed tokens written to `out[0..max_k]` (0 if no match).
    pub fn propose(self: *const PldMatcher, anchor_tok: u32, out: []u32, min_ngram: usize) usize {
        const h = self.history.items;
        const max_k = out.len;
        if (max_k == 0 or h.len < 3) return 0;

        // Suffix ending in `anchor_tok`: [..., h[len-3], h[len-2], h[len-1], anchor_tok]
        // Try 4-gram first
        if (h.len >= 3) {
            const a = h[h.len - 3];
            const b = h[h.len - 2];
            const c = h[h.len - 1];
            const d = anchor_tok;
            const slot = self.tab4[hash4(a, b, c, d)];
            if (slot != EMPTY and slot >= 3) {
                const idx: usize = slot;
                if (idx + 1 < h.len and h[idx] == d and h[idx - 1] == c and h[idx - 2] == b and h[idx - 3] == a) {
                    const avail = @min(max_k, h.len - (idx + 1));
                    @memcpy(out[0..avail], h[idx + 1 .. idx + 1 + avail]);
                    return avail;
                }
            }
        }

        // Try 3-gram if allowed (standalone PLD uses 3-gram; hybrid uses 4-gram for higher precision)
        if (min_ngram <= 3 and h.len >= 2) {
            const b = h[h.len - 2];
            const c = h[h.len - 1];
            const d = anchor_tok;
            const slot = self.tab3[hash3(b, c, d)];
            if (slot != EMPTY and slot >= 2) {
                const idx: usize = slot;
                if (idx + 1 < h.len and h[idx] == d and h[idx - 1] == c and h[idx - 2] == b) {
                    const avail = @min(max_k, h.len - (idx + 1));
                    @memcpy(out[0..avail], h[idx + 1 .. idx + 1 + avail]);
                    return avail;
                }
            }
        }
        return 0;
    }
};

// ============================================================================
// Draft Proposal & Exact Lossless Verification (Greedy + Leviathan/Chen)
// ============================================================================

pub const CandidateDist = struct {
    count: usize = 0,
    ids: [DFLASH2_SELECTOR_TOP_K]u32 = @splat(0),
    probs: [DFLASH2_SELECTOR_TOP_K]f64 = @splat(0.0),

    pub fn probOf(self: *const CandidateDist, tok: u32) f64 {
        for (0..self.count) |i| {
            if (self.ids[i] == tok) return self.probs[i];
        }
        return 0.0;
    }
};

pub const DraftProposal = struct {
    count: usize = 0,
    tokens: [MAX_DRAFT_TOKENS]u32 = @splat(0),
    /// Draft sampling distributions `q_k` (populated when `temperature > 0`; deterministic point mass when `from_pld` or greedy)
    q_dists: [MAX_DRAFT_TOKENS]CandidateDist = @splat(.{}),
    from_pld: bool = false,
};

pub const VerifyResult = struct {
    /// Number of draft tokens accepted (0..proposal.count)
    accepted: usize,
    /// Next token after accepted prefix (correction token if rejected, bonus token if all accepted)
    bonus_token: u32,
};

pub const TargetDist = struct {
    count: usize,
    ids: [128]u32,
    probs: [128]f64,

    pub fn probOf(self: *const TargetDist, tok: u32) f64 {
        for (0..self.count) |i| {
            if (self.ids[i] == tok) return self.probs[i];
        }
        return 0.0;
    }
};

/// Exact target distribution over the merged top-128 logits from both TP ranks.
pub fn buildTargetDistribution(
    local: *const kernels_mod.LocalTopKOutput,
    peer: *const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
) TargetDist {
    var merged: [128]kernels_mod.TopKEntry = undefined;
    var n: usize = 0;

    const c0: usize = @min(local.count, 64);
    for (0..c0) |i| {
        merged[n] = local.entries[i];
        n += 1;
    }
    const c1: usize = @min(peer.count, 64);
    for (0..c1) |i| {
        merged[n] = peer.entries[i];
        n += 1;
    }
    tiger.assertAlways(n > 0, "buildTargetDistribution requires >= 1 candidate");

    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    var out = TargetDist{
        .count = 1,
        .ids = @splat(0),
        .probs = @splat(0.0),
    };

    if (temperature <= 0.0) {
        out.count = 1;
        out.ids[0] = merged[0].token_id;
        out.probs[0] = 1.0;
        return out;
    }

    const limit: usize = if (top_k > 0) @min(@as(usize, top_k), n) else n;
    const inv_temp: f64 = 1.0 / @as(f64, temperature);
    const max_l: f64 = @as(f64, merged[0].logit);

    var sum_p: f64 = 0.0;
    for (0..limit) |i| {
        const p = @exp((@as(f64, merged[i].logit) - max_l) * inv_temp);
        out.ids[i] = merged[i].token_id;
        out.probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
        out.count = 1;
        out.ids[0] = merged[0].token_id;
        out.probs[0] = 1.0;
        return out;
    }

    var cutoff: usize = limit;
    if (top_p < 1.0 and top_p > 0.0) {
        const thresh = @as(f64, top_p) * sum_p;
        var cum: f64 = 0.0;
        cutoff = 1;
        for (0..limit) |i| {
            cum += out.probs[i];
            cutoff = i + 1;
            if (cum >= thresh) break;
        }
        sum_p = cum;
    }

    const inv_sum = 1.0 / sum_p;
    for (0..cutoff) |i| {
        out.probs[i] *= inv_sum;
    }
    out.count = cutoff;
    return out;
}

/// Exact Leviathan/Chen / Greedy block verification across `K = proposal.count` draft tokens.
/// `local_topks` & `peer_topks` have length `K + 1` (slot 0 predicts position after anchor, ..., slot K predicts bonus).
pub fn verifyBlock(
    proposal: *const DraftProposal,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: []const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) VerifyResult {
    const K = proposal.count;
    tiger.assertAlways(local_topks.len >= K + 1 and peer_topks.len >= K + 1, "verifyBlock needs K+1 target slots");

    // 1. Greedy fast path: 100% bitwise identical to non-speculative target argmax!
    if (temperature <= 0.0) {
        for (0..K) |k| {
            const p = buildTargetDistribution(&local_topks[k], &peer_topks[k], 0.0, 1.0, 0);
            const target_tok = p.ids[0];
            if (target_tok != proposal.tokens[k]) {
                return .{ .accepted = k, .bonus_token = target_tok };
            }
        }
        const p_bonus = buildTargetDistribution(&local_topks[K], &peer_topks[K], 0.0, 1.0, 0);
        return .{ .accepted = K, .bonus_token = p_bonus.ids[0] };
    }

    // 2. Stochastic exact Leviathan/Chen rejection sampling:
    //    Accept d_k with prob min(1, p(d_k) / q(d_k)); on reject, sample from norm(max(0, p - q)).
    for (0..K) |k| {
        const p = buildTargetDistribution(&local_topks[k], &peer_topks[k], temperature, top_p, top_k);
        const d_tok = proposal.tokens[k];
        const p_d = p.probOf(d_tok);
        const q_d = if (proposal.from_pld or proposal.q_dists[k].count == 0)
            1.0
        else
            proposal.q_dists[k].probOf(d_tok);

        const accept_prob: f64 = if (q_d <= 0.0) 0.0 else @min(1.0, p_d / q_d);
        const u = rng.nextF64();
        if (u < accept_prob) {
            continue;
        }

        // Rejected: sample from residual distribution norm(max(0, p(v) - q(v)))
        var res_probs: [128]f64 = undefined;
        var res_sum: f64 = 0.0;
        for (0..p.count) |i| {
            const q_v = if (proposal.from_pld or proposal.q_dists[k].count == 0)
                (if (p.ids[i] == d_tok) @as(f64, 1.0) else @as(f64, 0.0))
            else
                proposal.q_dists[k].probOf(p.ids[i]);
            const diff = @max(0.0, p.probs[i] - q_v);
            res_probs[i] = diff;
            res_sum += diff;
        }
        if (res_sum > 1e-12) {
            const r = rng.nextF64() * res_sum;
            var acc: f64 = 0.0;
            for (0..p.count) |i| {
                acc += res_probs[i];
                if (r < acc) return .{ .accepted = k, .bonus_token = p.ids[i] };
            }
            return .{ .accepted = k, .bonus_token = p.ids[p.count - 1] };
        }
        // Degenerate p == q fallback: sample directly from p
        const r = rng.nextF64();
        var acc: f64 = 0.0;
        for (0..p.count) |i| {
            acc += p.probs[i];
            if (r < acc) return .{ .accepted = k, .bonus_token = p.ids[i] };
        }
        return .{ .accepted = k, .bonus_token = p.ids[p.count - 1] };
    }

    // All K draft tokens accepted -> sample bonus token from p_K
    const p_bonus = buildTargetDistribution(&local_topks[K], &peer_topks[K], temperature, top_p, top_k);
    const r = rng.nextF64();
    var acc: f64 = 0.0;
    for (0..p_bonus.count) |i| {
        acc += p_bonus.probs[i];
        if (r < acc) return .{ .accepted = K, .bonus_token = p_bonus.ids[i] };
    }
    return .{ .accepted = K, .bonus_token = p_bonus.ids[p_bonus.count - 1] };
}

// ============================================================================
// Neural Drafter Weights & State (DFlash2 + DSpark, TP=2 Sharded!)
// ============================================================================

pub const DraftLinear = struct {
    data: GpuSlice = GpuSlice.empty,
    scale: GpuSlice = GpuSlice.empty, // [rows] f32 when is_fp8; [rows, cols/16] u8 E4M3 when is_nvfp4
    scale2: GpuSlice = GpuSlice.empty, // [rows] f32 per-row scale2 when is_nvfp4
    is_fp8: bool = false,
    is_nvfp4: bool = false,

    pub fn reserve(plan: *BudgetPlan, rows: usize, cols: usize, is_fp8: bool) void {
        reserveFmt(plan, rows, cols, if (is_fp8) .fp8 else .bf16);
    }

    pub fn reserveFmt(plan: *BudgetPlan, rows: usize, cols: usize, fmt: DraftMode) void {
        switch (fmt) {
            .bf16 => plan.reserveDefault(rows * cols * 2),
            .fp8 => {
                plan.reserveDefault(rows * cols);
                plan.reserveDefault(rows * 4);
            },
            .nvfp4 => {
                tiger.assertAlways(cols % constants.NVFP4_GROUP_SIZE == 0, "DraftLinear NVFP4 cols % 16 == 0");
                plan.reserveDefault(rows * (cols / 2));
                plan.reserveDefault(rows * (cols / constants.NVFP4_GROUP_SIZE));
                plan.reserveDefault(rows * 4);
            },
        }
    }

    pub fn alloc(a: *GpuArena, rows: usize, cols: usize, is_fp8: bool) DraftLinear {
        return allocFmt(a, rows, cols, if (is_fp8) .fp8 else .bf16);
    }

    pub fn allocFmt(a: *GpuArena, rows: usize, cols: usize, fmt: DraftMode) DraftLinear {
        return switch (fmt) {
            .bf16 => .{
                .data = a.allocDefault(rows * cols * 2),
                .scale = GpuSlice.empty,
                .scale2 = GpuSlice.empty,
                .is_fp8 = false,
                .is_nvfp4 = false,
            },
            .fp8 => .{
                .data = a.allocDefault(rows * cols),
                .scale = a.allocDefault(rows * 4),
                .scale2 = GpuSlice.empty,
                .is_fp8 = true,
                .is_nvfp4 = false,
            },
            .nvfp4 => .{
                .data = a.allocDefault(rows * (cols / 2)),
                .scale = a.allocDefault(rows * (cols / constants.NVFP4_GROUP_SIZE)),
                .scale2 = a.allocDefault(rows * 4),
                .is_fp8 = false,
                .is_nvfp4 = true,
            },
        };
    }

    /// Returns a zero-copy row-band view `[row_offset .. row_offset + rows)` of this `DraftLinear`.
    pub fn rowSlice(self: DraftLinear, row_offset: usize, rows: usize, cols: usize) DraftLinear {
        if (self.is_nvfp4) {
            const ppr = cols / 2;
            const gpr = cols / constants.NVFP4_GROUP_SIZE;
            return .{
                .data = self.data.subslice(row_offset * ppr, rows * ppr),
                .scale = self.scale.subslice(row_offset * gpr, rows * gpr),
                .scale2 = self.scale2.subslice(row_offset * 4, rows * 4),
                .is_fp8 = false,
                .is_nvfp4 = true,
            };
        }
        if (self.is_fp8) {
            return .{
                .data = self.data.subslice(row_offset * cols, rows * cols),
                .scale = self.scale.subslice(row_offset * 4, rows * 4),
                .scale2 = GpuSlice.empty,
                .is_fp8 = true,
                .is_nvfp4 = false,
            };
        }
        return .{
            .data = self.data.subslice(row_offset * cols * 2, rows * cols * 2),
            .scale = GpuSlice.empty,
            .scale2 = GpuSlice.empty,
            .is_fp8 = false,
            .is_nvfp4 = false,
        };
    }
};

/// Pure CPU helper (P7-L3): packs `rows` BF16 source rows of width `cols` into row band
/// `[dst_row_offset .. dst_row_offset + rows)` of a fused `DraftLinear` (`dst_data` + `dst_scale`).
/// When `is_fp8` is true, quantizes rows to FP8 E4M3FN with per-row F32 scales (bit-identical to split).
pub fn packFusedDraftLinearRows(
    src_bf16: []const u16,
    dst_data: []u8,
    dst_scale: []f32,
    is_fp8: bool,
    dst_row_offset: usize,
    rows: usize,
    cols: usize,
) void {
    tiger.assertEq(usize, src_bf16.len, rows * cols, "packFusedDraftLinearRows src len");
    if (!is_fp8) {
        const row_bytes = cols * 2;
        const byte_off = dst_row_offset * row_bytes;
        const byte_len = rows * row_bytes;
        tiger.assertAlways(byte_off + byte_len <= dst_data.len, "packFusedDraftLinearRows bf16 dst bounds");
        @memcpy(dst_data[byte_off .. byte_off + byte_len], std.mem.sliceAsBytes(src_bf16));
    } else {
        const byte_off = dst_row_offset * cols;
        const byte_len = rows * cols;
        tiger.assertAlways(byte_off + byte_len <= dst_data.len, "packFusedDraftLinearRows fp8 dst bounds");
        tiger.assertAlways(dst_row_offset + rows <= dst_scale.len, "packFusedDraftLinearRows fp8 scale bounds");
        weights_mod.quantizeBf16RowsToFp8(
            src_bf16,
            dst_data[byte_off .. byte_off + byte_len],
            dst_scale[dst_row_offset .. dst_row_offset + rows],
            rows,
            cols,
        );
    }
}

/// Pure CPU helper (P7-L3): copies `rows` contiguous rows of width `cols` from
/// `[src_row_offset .. src_row_offset + rows)` of `src` into `[dst_row_offset .. dst_row_offset + rows)`
/// of `dst` (bit-exact for both BF16 and FP8 `DraftLinear` layouts).
pub fn copyDraftLinearRows(
    src_data: []const u8,
    src_scale: []const f32,
    dst_data: []u8,
    dst_scale: []f32,
    is_fp8: bool,
    src_row_offset: usize,
    dst_row_offset: usize,
    rows: usize,
    cols: usize,
) void {
    if (!is_fp8) {
        const row_bytes = cols * 2;
        const s_off = src_row_offset * row_bytes;
        const d_off = dst_row_offset * row_bytes;
        const len = rows * row_bytes;
        tiger.assertAlways(s_off + len <= src_data.len and d_off + len <= dst_data.len, "copyDraftLinearRows bf16 bounds");
        @memcpy(dst_data[d_off .. d_off + len], src_data[s_off .. s_off + len]);
    } else {
        const s_off = src_row_offset * cols;
        const d_off = dst_row_offset * cols;
        const len = rows * cols;
        tiger.assertAlways(s_off + len <= src_data.len and d_off + len <= dst_data.len, "copyDraftLinearRows fp8 data bounds");
        tiger.assertAlways(src_row_offset + rows <= src_scale.len and dst_row_offset + rows <= dst_scale.len, "copyDraftLinearRows fp8 scale bounds");
        @memcpy(dst_data[d_off .. d_off + len], src_data[s_off .. s_off + len]);
        @memcpy(dst_scale[dst_row_offset .. dst_row_offset + rows], src_scale[src_row_offset .. src_row_offset + rows]);
    }
}

pub const DFlash2LayerWeights = struct {
    input_layernorm: GpuSlice = GpuSlice.empty, // [8192] bf16
    post_attn_layernorm: GpuSlice = GpuSlice.empty, // [8192] bf16
    attn_conv_base: GpuSlice = GpuSlice.empty, // [2, 2, 8192] bf16
    attn_conv_proj: DraftLinear = .{}, // [2048, 8192] bf16 or fp8
    mlp_conv_base: GpuSlice = GpuSlice.empty, // [2, 2, 8192] bf16
    mlp_conv_proj: DraftLinear = .{}, // [2048, 8192] bf16 or fp8
    q_proj: DraftLinear = .{}, // [4096, 8192] (TP row-sharded; zero-copy subslice when fused_weights)
    k_proj: DraftLinear = .{}, // [512, 8192] (TP row-sharded; zero-copy subslice when fused_weights)
    v_proj: DraftLinear = .{}, // [512, 8192] (TP row-sharded; zero-copy subslice when fused_weights)
    /// Phase 7A Lever P7-L3: fused [Q; K; V] = [q_local + 2 * kv_local, H] (exact same RAM as split)
    qkv_proj: DraftLinear = .{},
    q_norm: GpuSlice = GpuSlice.empty, // [128] bf16
    k_norm: GpuSlice = GpuSlice.empty, // [128] bf16
    o_proj: DraftLinear = .{}, // [8192, 4096] (TP col-sharded)
    gate_proj: DraftLinear = .{}, // [14336, 8192] (TP row-sharded; zero-copy subslice when fused_weights)
    up_proj: DraftLinear = .{}, // [14336, 8192] (TP row-sharded; zero-copy subslice when fused_weights)
    /// Phase 7A Lever P7-L3: fused [Gate; Up] = [2 * inter_local, H] (exact same RAM as split)
    gate_up_proj: DraftLinear = .{},
    down_proj: DraftLinear = .{}, // [8192, 14336] (TP col-sharded)
    k_cache: GpuSlice = GpuSlice.empty, // [num_draft_slots, 4, DRAFT_KV_CAPACITY, 128] bf16
    v_cache: GpuSlice = GpuSlice.empty, // [num_draft_slots, 4, DRAFT_KV_CAPACITY, 128] bf16
    /// Phase 7 Lever P7-L7: 64-tok paged RadixDraftCache GPU pool [num_draft_pool_pages, 4, 64, 128] bf16
    pool_k: GpuSlice = GpuSlice.empty,
    pool_v: GpuSlice = GpuSlice.empty,
};

const DSparkLayerWeights = struct {
    pre_qkv_norm: GpuSlice = GpuSlice.empty, // [8192] bf16 (1+w)
    pre_ffn_norm: GpuSlice = GpuSlice.empty, // [8192] bf16 (1+w)
    post_ffn_norm: GpuSlice = GpuSlice.empty, // [8192] bf16 (1+w)
    add_attn_alpha: GpuSlice = GpuSlice.empty, // [8192] f32
    add_attn_beta: GpuSlice = GpuSlice.empty, // [8192] f32
    add_ffn_alpha: GpuSlice = GpuSlice.empty, // [8192] f32
    add_ffn_beta: GpuSlice = GpuSlice.empty, // [8192] f32
    q_proj: GpuSlice = GpuSlice.empty, // [4096, 8192] bf16 (TP row-sharded)
    k_proj: GpuSlice = GpuSlice.empty, // [512, 8192] bf16 (TP row-sharded)
    v_proj: GpuSlice = GpuSlice.empty, // [512, 8192] bf16 (TP row-sharded)
    o_gate_proj: GpuSlice = GpuSlice.empty, // [4096, 8192] bf16 (TP row-sharded)
    o_proj: GpuSlice = GpuSlice.empty, // [8192, 4096] bf16 (TP col-sharded)
    gate_proj: GpuSlice = GpuSlice.empty, // [8192, 8192] bf16 (TP row-sharded)
    up_proj: GpuSlice = GpuSlice.empty, // [8192, 8192] bf16 (TP row-sharded)
    down_proj: GpuSlice = GpuSlice.empty, // [8192, 8192] bf16 (TP col-sharded)
    k_cache: GpuSlice = GpuSlice.empty, // [8, DRAFT_KV_CAPACITY, 64] bf16
    v_cache: GpuSlice = GpuSlice.empty, // [8, DRAFT_KV_CAPACITY, 64] bf16
};

pub const Speculator = struct {
    allocator: Allocator,
    mode: SpecMode, // Resolved active mode (.pld, .dflash2, or .dspark)
    enable_pld: bool,
    rank: u32,
    world_size: u32,
    tap_layers: [NUM_TAP_LAYERS]usize = @splat(0),
    tap_mask: u64 = 0,
    ctx_len: usize = 0,
    /// Monotonic lower bound of intact positions in the draft SWA-2048 ring
    /// (tracks both skipped prefill heads and ring-wrap overwrites).
    valid_start: usize = 0,
    has_ctx: bool = false,
    /// Phase 7 Lever P7-L4/P7-L7: per-slot DFlash2 SWA-2048 ring metadata (1..MAX_DRAFT_SLOTS)
    num_draft_slots: usize = 1,
    num_draft_pool_pages: u32 = 0,
    slot_ctx_len: [MAX_DRAFT_SLOTS]usize = @splat(0),
    slot_valid_start: [MAX_DRAFT_SLOTS]usize = @splat(0),
    slot_has_ctx: [MAX_DRAFT_SLOTS]bool = @splat(false),

    pld: PldMatcher,
    dk: ?DraftKernelSet = null,
    arena: ?GpuArena = null,

    // Shared target tap + draft scratch buffers (allocated in `arena` for neural modes)
    profile: bool = false,
    prof_calls: u64 = 0,
    prof_attn_cb_ns: u64 = 0,
    prof_attn_rdma_ns: u64 = 0,
    prof_mlp_cb_ns: u64 = 0,
    prof_mlp_rdma_ns: u64 = 0,
    prof_head_cb_ns: u64 = 0,
    prof_topk_rdma_ns: u64 = 0,
    tap_buf: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 5, 8192] bf16
    max_ctx_batch: usize = 0,
    fc_w: DraftLinear = .{}, // [4096, 40960] bf16 or fp8 (TP row-sharded if world==2 else [8192, 40960])
    half_act_buf: GpuSlice = GpuSlice.empty, // FP16 activation scratch for hardware FP8 NAX
    hidden_norm: GpuSlice = GpuSlice.empty, // [8192] bf16
    final_norm: GpuSlice = GpuSlice.empty, // [8192] bf16

    // Neural draft scratch
    tok_ids: GpuSlice = GpuSlice.empty, // [8] u32
    ctx_fc_part: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 4096] bf16
    ctx_fc_full: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 8192] bf16
    ctx_hidden: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 8192] bf16
    ctx_k_tmp: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 512] bf16
    ctx_v_tmp: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 512] bf16
    /// Phase 7A Lever P7-L3: stacked 5-layer context [K; V] output scratch [max_ctx_batch, 5 * 2 * kv_local] bf16
    ctx_kv_tmp: GpuSlice = GpuSlice.empty,
    /// Phase 7A Lever P7-L3: fused QKV [8, q_local + 2*kv_local] & Gate+Up [8, 2*inter_local] scratch
    qkv_tmp: GpuSlice = GpuSlice.empty,
    gate_up_tmp: GpuSlice = GpuSlice.empty,
    h_buf: GpuSlice = GpuSlice.empty, // [8, 8192] bf16
    res_buf: GpuSlice = GpuSlice.empty, // [8, 8192] bf16
    norm_buf: GpuSlice = GpuSlice.empty, // [8, 8192] bf16
    conv_proj_buf: GpuSlice = GpuSlice.empty, // [8, 2048] bf16
    conv_out_buf: GpuSlice = GpuSlice.empty, // [8, 8192] bf16
    q_buf: GpuSlice = GpuSlice.empty, // [8, 4096] bf16
    k_buf: GpuSlice = GpuSlice.empty, // [8, 512] bf16
    v_buf: GpuSlice = GpuSlice.empty, // [8, 512] bf16
    ogate_buf: GpuSlice = GpuSlice.empty, // [8, 4096] bf16
    attn_out: GpuSlice = GpuSlice.empty, // [8, 4096] bf16
    attn_part_o: GpuSlice = GpuSlice.empty, // P17-L2a: [256, HQ, 128] f32 (4 MiB TP=2)
    attn_part_ml: GpuSlice = GpuSlice.empty, // P17-L2a: [256, HQ] float2 (64 KiB TP=2)
    branch_buf: GpuSlice = GpuSlice.empty, // [8, 8192] bf16
    mlp_gate: GpuSlice = GpuSlice.empty, // [8, 14336] bf16
    mlp_up: GpuSlice = GpuSlice.empty, // [8, 14336] bf16
    mlp_mid: GpuSlice = GpuSlice.empty, // [8, 14336] bf16
    stream_a: GpuSlice = GpuSlice.empty, // [8, 8192] f32 (DSpark)
    stream_b: GpuSlice = GpuSlice.empty, // [8, 8192] f32 (DSpark)
    sel_hidden_out: GpuSlice = GpuSlice.empty, // [8, 256] bf16 (DFlash2)
    markov_vec: GpuSlice = GpuSlice.empty, // [512] bf16 (DSpark)
    base_logits: GpuSlice = GpuSlice.empty, // [MAX_DRAFT_PRED_BATCH, 101024] f32
    step_logits: GpuSlice = GpuSlice.empty, // [101024] f32 (DSpark)
    topk_local: GpuSlice = GpuSlice.empty, // [MAX_DRAFT_BATCH] LocalTopKOutput
    pred_h_buf: GpuSlice = GpuSlice.empty, // [MAX_DRAFT_PRED_BATCH, 8192] bf16 (P8-L1 batched lm_head)
    tap_gather_buf: GpuSlice = GpuSlice.empty, // [MAX_DRAFT_BATCH, 5, 8192] bf16 (P8-L1 batched ingest)
    dummy_zero: GpuSlice = GpuSlice.empty, // 256 B
    /// Phase 8 Lever P8-L2: optional lossless draft-only FP8 copy of target lm_head (0.82 GiB/rank)
    lm_head_fp8: DraftLinear = .{},
    lm_head_fp8_arena: ?GpuArena = null,
    /// Phase 14 Lever P14-L2: optional lossless TP=1 full-vocab NVFP4 draft-only lm_head on Rank 0 (0.91 GiB)
    lm_head_nvfp4: DraftLinear = .{},
    lm_head_nvfp4_arena: ?GpuArena = null,

    // Mode-specific weights
    dflash2_layers: [DRAFT_NUM_LAYERS]DFlash2LayerWeights = @splat(.{}),
    /// Phase 7A Lever P7-L3: stacked 5-layer [K_0; V_0; ...; K_4; V_4] context weights [5 * 2 * kv_local, H]
    ctx_kv_stacked: DraftLinear = .{},
    sel_hidden_proj: GpuSlice = GpuSlice.empty, // [256, 8192] bf16 (Rank 0)
    sel_pred_cb: GpuSlice = GpuSlice.empty, // [202048, 256] bf16 (Rank 0)
    sel_succ_cb: GpuSlice = GpuSlice.empty, // [202048, 256] bf16 (Rank 0)

    dspark_layers: [DRAFT_NUM_LAYERS]DSparkLayerWeights = @splat(.{}),
    markov_w1: GpuSlice = GpuSlice.empty, // [202048, 512] bf16
    markov_w2_local: GpuSlice = GpuSlice.empty, // [101024, 512] bf16

    /// Phase 6 Lever P6-L2: use 16x64 sg4 small-NAX for B=4..15 dense projections
    use_small_nax: bool = false,
    /// Phase 6 Lever P6-L7a: lossless load-time FP8 quantization for DFlash2 projections
    draft_mode: DraftMode = .bf16,
    /// Phase 6 Lever P6-L7b: adaptive K confidence early-exit in CandidateSelector
    adaptive_k: bool = false,
    /// Phase 7A Lever P7-L3: fused DFlash2 [Q; K; V], [Gate; Up], and stacked 5-layer [K; V] context weights
    fused_weights: bool = false,
    /// Phase 8 Lever P8-L2: use NAX lm_head (16x64 / 32x64) inside DFlash2
    use_lm_head_nax: bool = false,
    /// Phase 10 Lever P10-L7a: expand DFlash2 tree to 16 nodes / 3-way early branching
    spec_tree_16: bool = false,
    /// Phase 14 Lever P14-L3: MoE-aware entropy-adaptive tree budget (N in [6..16])
    spec_tree_adaptive: bool = false,
    /// Phase 14 Lever P14-L3: calibrated per-slot adaptive-K in batched c4 decode
    batched_adaptive_k: bool = false,

    stats: SpecStats = .{},

    pub fn resolveAutoMode(draft_dir_opt: ?[]const u8) SpecMode {
        if (draft_dir_opt) |d| {
            if (std.mem.indexOf(u8, d, "DSpark") != null or std.mem.indexOf(u8, d, "dspark") != null) return .dspark;
            if (std.mem.indexOf(u8, d, "DFlash") != null or std.mem.indexOf(u8, d, "dflash") != null) return .dflash2;
        }
        // Prefer DFlash2 (higher published acceptance: 3.25-5.37 tok/cycle), fallback DSpark, fallback PLD
        if (fileExists(DFLASH2_DEFAULT_DIR ++ "/model.safetensors")) return .dflash2;
        if (fileExists(DSPARK_DEFAULT_DIR ++ "/model.safetensors")) return .dspark;
        return .pld;
    }

    fn fileExists(path: []const u8) bool {
        var buf: [512]u8 = undefined;
        if (path.len + 1 > buf.len) return false;
        @memcpy(buf[0..path.len], path);
        buf[path.len] = 0;
        const F_OK: c_int = 0;
        const access_fn = struct {
            extern "c" fn access(p: [*:0]const u8, mode: c_int) c_int;
        }.access;
        return access_fn(@ptrCast(&buf), F_OK) == 0;
    }

    fn loadDraftRows(
        store: *const st_mod.SafetensorsStore,
        info: st_mod.TensorInfo,
        row_start: usize,
        rows: usize,
        cols: usize,
        dst: *const DraftLinear,
        fp8_tmp_u16: ?[]u16,
    ) !void {
        try loadDraftRowsAt(store, info, row_start, rows, cols, dst, 0, fp8_tmp_u16);
    }

    fn loadDraftRowsAt(
        store: *const st_mod.SafetensorsStore,
        info: st_mod.TensorInfo,
        row_start: usize,
        rows: usize,
        cols: usize,
        dst: *const DraftLinear,
        dst_row_offset: usize,
        quant_tmp_u16: ?[]u16,
    ) !void {
        if (dst.is_nvfp4) {
            const tmp = quant_tmp_u16.?[0 .. rows * cols];
            try store.readRows(info, row_start, rows, std.mem.sliceAsBytes(tmp));
            const ppr = cols / 2;
            const gpr = cols / constants.NVFP4_GROUP_SIZE;
            weights_mod.quantizeBf16RowsToNvfp4PerRow(
                tmp,
                dst.data.asBytes()[dst_row_offset * ppr .. (dst_row_offset + rows) * ppr],
                dst.scale.asBytes()[dst_row_offset * gpr .. (dst_row_offset + rows) * gpr],
                dst.scale2.asSlice(f32)[dst_row_offset .. dst_row_offset + rows],
                rows,
                cols,
            );
        } else if (dst.is_fp8) {
            const tmp = quant_tmp_u16.?[0 .. rows * cols];
            try store.readRows(info, row_start, rows, std.mem.sliceAsBytes(tmp));
            packFusedDraftLinearRows(tmp, dst.data.asBytes(), dst.scale.asSlice(f32), true, dst_row_offset, rows, cols);
        } else {
            const row_bytes = cols * 2;
            const byte_off = dst_row_offset * row_bytes;
            try store.readRows(info, row_start, rows, dst.data.asBytes()[byte_off .. byte_off + rows * row_bytes]);
        }
    }

    fn loadDraftStrided2D(
        store: *const st_mod.SafetensorsStore,
        info: st_mod.TensorInfo,
        rows: usize,
        full_row_bytes: usize,
        col_byte_off: usize,
        local_cols: usize,
        dst: *const DraftLinear,
        scratch_io: []u8,
        quant_tmp_u16: ?[]u16,
    ) !void {
        if (dst.is_nvfp4) {
            const tmp = quant_tmp_u16.?[0 .. rows * local_cols];
            try store.readStrided2D(info, 0, rows, full_row_bytes, col_byte_off, local_cols * 2, std.mem.sliceAsBytes(tmp), scratch_io);
            weights_mod.quantizeBf16RowsToNvfp4PerRow(tmp, dst.data.asBytes(), dst.scale.asBytes(), dst.scale2.asSlice(f32), rows, local_cols);
        } else if (dst.is_fp8) {
            const tmp = quant_tmp_u16.?[0 .. rows * local_cols];
            try store.readStrided2D(info, 0, rows, full_row_bytes, col_byte_off, local_cols * 2, std.mem.sliceAsBytes(tmp), scratch_io);
            weights_mod.quantizeBf16RowsToFp8(tmp, dst.data.asBytes(), dst.scale.asSlice(f32), rows, local_cols);
        } else {
            try store.readStrided2D(info, 0, rows, full_row_bytes, col_byte_off, local_cols * 2, dst.data.asBytes(), scratch_io);
        }
    }

    pub fn init(
        allocator: Allocator,
        ctx: *metal.Context,
        requested_mode: SpecMode,
        enable_pld: bool,
        draft_dir_opt: ?[]const u8,
        rank: u32,
        world_size: u32,
        max_chunk: usize,
        draft_mode: DraftMode,
        verbose: bool,
    ) !Speculator {
        return initEx(allocator, ctx, requested_mode, enable_pld, draft_dir_opt, rank, world_size, max_chunk, draft_mode, verbose, false);
    }

    pub fn initEx(
        allocator: Allocator,
        ctx: *metal.Context,
        requested_mode: SpecMode,
        enable_pld: bool,
        draft_dir_opt: ?[]const u8,
        rank: u32,
        world_size: u32,
        max_chunk: usize,
        draft_mode: DraftMode,
        verbose: bool,
        fused_weights: bool,
    ) !Speculator {
        return initEx2(allocator, ctx, requested_mode, enable_pld, draft_dir_opt, rank, world_size, max_chunk, draft_mode, verbose, fused_weights, 1, 0, null);
    }

    pub fn initEx2(
        allocator: Allocator,
        ctx: *metal.Context,
        requested_mode: SpecMode,
        enable_pld: bool,
        draft_dir_opt: ?[]const u8,
        rank: u32,
        world_size: u32,
        max_chunk: usize,
        draft_mode: DraftMode,
        verbose: bool,
        fused_weights: bool,
        num_draft_slots_in: usize,
        num_draft_pool_pages_in: u32,
        first_touch_ks: ?*const kernels_mod.KernelSet,
    ) !Speculator {
        const mode = if (requested_mode == .auto) resolveAutoMode(draft_dir_opt) else requested_mode;
        tiger.assertAlways(mode != .off, "Speculator.init called with .off");
        const num_draft_slots: usize = if (mode == .dflash2) @min(@max(num_draft_slots_in, 1), MAX_DRAFT_SLOTS) else 1;
        const num_draft_pool_pages: u32 = if (mode == .dflash2) num_draft_pool_pages_in else 0;

        var pld = try PldMatcher.init(allocator);
        errdefer pld.deinit();

        if (mode == .pld) {
            if (verbose) {
                std.debug.print("[spec] rank={d} mode=pld ready (O(1) n-gram lookup, 0 MiB GPU RAM)\n", .{rank});
            }
            return .{
                .allocator = allocator,
                .mode = .pld,
                .enable_pld = true,
                .rank = rank,
                .world_size = world_size,
                .pld = pld,
                .draft_mode = draft_mode,
                .fused_weights = false,
            };
        }

        const use_fp8 = (mode == .dflash2 and draft_mode == .fp8);
        const use_nvfp4 = (mode == .dflash2 and draft_mode == .nvfp4);
        const lin_fmt: DraftMode = if (mode == .dflash2) draft_mode else .bf16;
        // Quantize conv_proj ([2048, 8192]) in the same format as draft linear layers (NVFP4: 9.4 MB/call, 512 TGs!)
        const conv_fmt: DraftMode = lin_fmt;
        const use_fused = (mode == .dflash2 and fused_weights);

        const dir = draft_dir_opt orelse switch (mode) {
            .dflash2 => DFLASH2_DEFAULT_DIR,
            .dspark => DSPARK_DEFAULT_DIR,
            else => unreachable,
        };

        var dk = try DraftKernelSet.init(ctx);
        errdefer dk.deinit();

        var store = try st_mod.SafetensorsStore.openDir(allocator, dir);
        defer store.deinit();

        const H = constants.HIDDEN_SIZE;
        const tp = @as(usize, world_size);
        const fc_rows = H / tp;
        // Phase 18 Lever P18-L1: DFlash2 SWA window is 2048; capping tap_buf/ctx_* at 2048 saves 660 MiB at chunk=8192!
        const max_ctx_b = @min(@max(max_chunk, MAX_DRAFT_BATCH), DRAFT_SWA_WINDOW);
        const v_local = constants.VOCAB_SIZE / tp;
        const draft_b: usize = if (mode == .dflash2) MAX_DRAFT_BATCH else 8;
        const draft_pred_b: usize = if (mode == .dflash2) MAX_DRAFT_PRED_BATCH else MAX_DRAFT_TOKENS;
        const half_act_bytes: usize = if (use_fp8) @max(max_ctx_b * H * 2, draft_b * NUM_TAP_LAYERS * H * 2) else (draft_b * H * 2);

        // Plan unified GPU arena for draft weights + KV + scratch
        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        // Tap & common scratch
        plan.reserveDefault(max_ctx_b * NUM_TAP_LAYERS * H * 2); // tap_buf
        DraftLinear.reserveFmt(&plan, fc_rows, NUM_TAP_LAYERS * H, lin_fmt); // fc_w
        if (half_act_bytes > 0) plan.reserveDefault(half_act_bytes); // half_act_buf
        plan.reserveDefault(H * 2); // hidden_norm
        plan.reserveDefault(H * 2); // final_norm
        plan.reserveDefault(draft_b * 4); // tok_ids
        plan.reserveDefault(max_ctx_b * fc_rows * 2); // ctx_fc_part
        plan.reserveDefault(max_ctx_b * H * 2); // ctx_fc_full
        plan.reserveDefault(max_ctx_b * H * 2); // ctx_hidden
        plan.reserveDefault(max_ctx_b * (512 * 2 / tp) * 2); // ctx_k_tmp (512 for TP=2, 1024 for TP=1)
        plan.reserveDefault(max_ctx_b * (512 * 2 / tp) * 2); // ctx_v_tmp
        plan.reserveDefault(draft_b * H * 2); // h_buf
        plan.reserveDefault(draft_b * H * 2); // res_buf
        plan.reserveDefault(draft_b * H * 2); // norm_buf
        plan.reserveDefault(draft_b * DFLASH2_CONV_PROJ_DIM * 2); // conv_proj_buf
        plan.reserveDefault(draft_b * H * 2); // conv_out_buf
        plan.reserveDefault(draft_b * (H / tp) * 2); // q_buf
        plan.reserveDefault(draft_b * (1024 / tp) * 2); // k_buf
        plan.reserveDefault(draft_b * (1024 / tp) * 2); // v_buf
        plan.reserveDefault(draft_b * (H / tp) * 2); // ogate_buf
        plan.reserveDefault(draft_b * (H / tp) * 2); // attn_out
        if (mode == .dflash2) {
            plan.reserveDefault(256 * (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM * 4); // attn_part_o (4 MiB TP=2)
            plan.reserveDefault(256 * (DFLASH2_Q_HEADS / tp) * 8); // attn_part_ml (64 KiB TP=2)
        }
        plan.reserveDefault(draft_b * H * 2); // branch_buf
        const max_inter_local = DFLASH2_INTERMEDIATE / tp;
        plan.reserveDefault(draft_b * max_inter_local * 2); // mlp_gate
        plan.reserveDefault(draft_b * max_inter_local * 2); // mlp_up
        plan.reserveDefault(draft_b * max_inter_local * 2); // mlp_mid
        plan.reserveDefault(draft_b * H * 4); // stream_a
        plan.reserveDefault(draft_b * H * 4); // stream_b
        plan.reserveDefault(draft_b * DFLASH2_SELECTOR_RANK * 2); // sel_hidden_out
        plan.reserveDefault(DSPARK_MARKOV_RANK * 2); // markov_vec
        plan.reserveDefault(draft_pred_b * v_local * 4); // base_logits
        plan.reserveDefault(v_local * 4); // step_logits
        plan.reserveDefault(draft_b * @sizeOf(kernels_mod.LocalTopKOutput)); // topk_local
        plan.reserveDefault(draft_pred_b * H * 2); // pred_h_buf
        plan.reserveDefault(draft_b * NUM_TAP_LAYERS * H * 2); // tap_gather_buf
        plan.reserveDefault(256); // dummy_zero

        if (mode == .dflash2) {
            const q_local = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096 (TP=2) or 8192 (TP=1)
            const kv_local = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512 (TP=2) or 1024 (TP=1)
            const inter_local = DFLASH2_INTERMEDIATE / tp; // 14336 (TP=2) or 28672 (TP=1)
            if (use_fused) {
                DraftLinear.reserveFmt(&plan, DRAFT_NUM_LAYERS * 2 * kv_local, H, lin_fmt); // ctx_kv_stacked
                plan.reserveDefault(max_ctx_b * DRAFT_NUM_LAYERS * 2 * kv_local * 2); // ctx_kv_tmp
                plan.reserveDefault(draft_b * (q_local + 2 * kv_local) * 2); // qkv_tmp
                plan.reserveDefault(draft_b * 2 * inter_local * 2); // gate_up_tmp
            }
            for (0..DRAFT_NUM_LAYERS) |_| {
                plan.reserveDefault(H * 2); // input_layernorm
                plan.reserveDefault(H * 2); // post_attn_layernorm
                plan.reserveDefault(2 * 2 * H * 2); // attn_conv_base
                DraftLinear.reserveFmt(&plan, DFLASH2_CONV_PROJ_DIM, H, conv_fmt); // attn_conv_proj
                plan.reserveDefault(2 * 2 * H * 2); // mlp_conv_base
                DraftLinear.reserveFmt(&plan, DFLASH2_CONV_PROJ_DIM, H, conv_fmt); // mlp_conv_proj
                if (use_fused) {
                    DraftLinear.reserveFmt(&plan, q_local + 2 * kv_local, H, lin_fmt); // qkv_proj
                } else {
                    DraftLinear.reserveFmt(&plan, q_local, H, lin_fmt); // q_proj
                    DraftLinear.reserveFmt(&plan, kv_local, H, lin_fmt); // k_proj
                    DraftLinear.reserveFmt(&plan, kv_local, H, lin_fmt); // v_proj
                }
                plan.reserveDefault(DFLASH2_HEAD_DIM * 2); // q_norm
                plan.reserveDefault(DFLASH2_HEAD_DIM * 2); // k_norm
                DraftLinear.reserveFmt(&plan, H, q_local, lin_fmt); // o_proj
                if (use_fused) {
                    DraftLinear.reserveFmt(&plan, 2 * inter_local, H, lin_fmt); // gate_up_proj
                } else {
                    DraftLinear.reserveFmt(&plan, inter_local, H, lin_fmt); // gate_proj
                    DraftLinear.reserveFmt(&plan, inter_local, H, lin_fmt); // up_proj
                }
                DraftLinear.reserveFmt(&plan, H, inter_local, lin_fmt); // down_proj
                plan.reserveDefault(num_draft_slots * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2); // k_cache
                plan.reserveDefault(num_draft_slots * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2); // v_cache
                if (num_draft_pool_pages > 0) {
                    const pool_bytes = @as(usize, num_draft_pool_pages) * (DFLASH2_KV_HEADS / tp) * 64 * DFLASH2_HEAD_DIM * 2;
                    plan.reserveDefault(pool_bytes); // pool_k
                    plan.reserveDefault(pool_bytes); // pool_v
                }
            }
            if (rank == 0) {
                plan.reserveDefault(DFLASH2_SELECTOR_RANK * H * 2); // sel_hidden_proj
                plan.reserveDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2); // sel_pred_cb
                plan.reserveDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2); // sel_succ_cb
            }
        } else {
            // DSpark
            const q_local = (DSPARK_Q_HEADS / tp) * DSPARK_HEAD_DIM; // 4096
            const kv_local = (DSPARK_KV_HEADS / tp) * DSPARK_HEAD_DIM; // 512
            const inter_local = DSPARK_INTERMEDIATE / tp; // 8192
            for (0..DRAFT_NUM_LAYERS) |_| {
                plan.reserveDefault(H * 2); // pre_qkv_norm
                plan.reserveDefault(H * 2); // pre_ffn_norm
                plan.reserveDefault(H * 2); // post_ffn_norm
                plan.reserveDefault(H * 4); // add_attn_alpha
                plan.reserveDefault(H * 4); // add_attn_beta
                plan.reserveDefault(H * 4); // add_ffn_alpha
                plan.reserveDefault(H * 4); // add_ffn_beta
                plan.reserveDefault(q_local * H * 2); // q_proj
                plan.reserveDefault(kv_local * H * 2); // k_proj
                plan.reserveDefault(kv_local * H * 2); // v_proj
                plan.reserveDefault(q_local * H * 2); // o_gate_proj
                plan.reserveDefault(H * q_local * 2); // o_proj
                plan.reserveDefault(inter_local * H * 2); // gate_proj
                plan.reserveDefault(inter_local * H * 2); // up_proj
                plan.reserveDefault(H * inter_local * 2); // down_proj
                plan.reserveDefault((DSPARK_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DSPARK_HEAD_DIM * 2); // k_cache
                plan.reserveDefault((DSPARK_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DSPARK_HEAD_DIM * 2); // v_cache
            }
            plan.reserveDefault(constants.VOCAB_SIZE * DSPARK_MARKOV_RANK * 2); // markov_w1
            plan.reserveDefault(v_local * DSPARK_MARKOV_RANK * 2); // markov_w2_local
        }

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);
        try arena.commit(ctx);
        if (first_touch_ks) |ks| {
            try ctx.cmdBegin();
            try ctx.encBegin();
            for (0..arena.num_slabs) |si| {
                ks.dispatchFirstTouchPages(ctx, arena.slabs[si].base_gpu, arena.slabs[si].capacity);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
        }

        var sp = Speculator{
            .allocator = allocator,
            .mode = mode,
            .enable_pld = enable_pld,
            .rank = rank,
            .world_size = world_size,
            .pld = pld,
            .dk = dk,
            .arena = arena,
            .max_ctx_batch = max_ctx_b,
            .draft_mode = draft_mode,
            .fused_weights = use_fused,
            .num_draft_slots = num_draft_slots,
            .num_draft_pool_pages = num_draft_pool_pages,
        };

        const tap_list = if (mode == .dflash2) DFLASH2_TAP_LAYERS else DSPARK_TAP_LAYERS;
        sp.tap_layers = tap_list;
        var mask: u64 = 0;
        for (tap_list) |l| mask |= (@as(u64, 1) << @intCast(l));
        sp.tap_mask = mask;

        // Allocate common buffers
        const a = &sp.arena.?;
        sp.tap_buf = a.allocDefault(max_ctx_b * NUM_TAP_LAYERS * H * 2);
        sp.fc_w = DraftLinear.allocFmt(a, fc_rows, NUM_TAP_LAYERS * H, lin_fmt);
        if (half_act_bytes > 0) sp.half_act_buf = a.allocDefault(half_act_bytes);
        sp.hidden_norm = a.allocDefault(H * 2);
        sp.final_norm = a.allocDefault(H * 2);
        sp.tok_ids = a.allocDefault(draft_b * 4);
        sp.ctx_fc_part = a.allocDefault(max_ctx_b * fc_rows * 2);
        sp.ctx_fc_full = a.allocDefault(max_ctx_b * H * 2);
        sp.ctx_hidden = a.allocDefault(max_ctx_b * H * 2);
        sp.ctx_k_tmp = a.allocDefault(max_ctx_b * (1024 / tp) * 2);
        sp.ctx_v_tmp = a.allocDefault(max_ctx_b * (1024 / tp) * 2);
        sp.h_buf = a.allocDefault(draft_b * H * 2);
        sp.res_buf = a.allocDefault(draft_b * H * 2);
        sp.norm_buf = a.allocDefault(draft_b * H * 2);
        sp.conv_proj_buf = a.allocDefault(draft_b * DFLASH2_CONV_PROJ_DIM * 2);
        sp.conv_out_buf = a.allocDefault(draft_b * H * 2);
        sp.q_buf = a.allocDefault(draft_b * (H / tp) * 2);
        sp.k_buf = a.allocDefault(draft_b * (1024 / tp) * 2);
        sp.v_buf = a.allocDefault(draft_b * (1024 / tp) * 2);
        sp.ogate_buf = a.allocDefault(draft_b * (H / tp) * 2);
        sp.attn_out = a.allocDefault(draft_b * (H / tp) * 2);
        if (mode == .dflash2) {
            sp.attn_part_o = a.allocDefault(256 * (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM * 4);
            sp.attn_part_ml = a.allocDefault(256 * (DFLASH2_Q_HEADS / tp) * 8);
        }
        sp.branch_buf = a.allocDefault(draft_b * H * 2);
        sp.mlp_gate = a.allocDefault(draft_b * max_inter_local * 2);
        sp.mlp_up = a.allocDefault(draft_b * max_inter_local * 2);
        sp.mlp_mid = a.allocDefault(draft_b * max_inter_local * 2);
        sp.stream_a = a.allocDefault(draft_b * H * 4);
        sp.stream_b = a.allocDefault(draft_b * H * 4);
        sp.sel_hidden_out = a.allocDefault(draft_b * DFLASH2_SELECTOR_RANK * 2);
        sp.markov_vec = a.allocDefault(DSPARK_MARKOV_RANK * 2);
        sp.base_logits = a.allocDefault(draft_pred_b * v_local * 4);
        sp.step_logits = a.allocDefault(v_local * 4);
        sp.topk_local = a.allocDefault(draft_b * @sizeOf(kernels_mod.LocalTopKOutput));
        sp.pred_h_buf = a.allocDefault(draft_pred_b * H * 2);
        sp.tap_gather_buf = a.allocDefault(draft_b * NUM_TAP_LAYERS * H * 2);
        sp.dummy_zero = a.allocDefault(256);
        @memset(sp.dummy_zero.asBytes(), 0);

        // Load common tensors: fc.weight (TP row-sharded!), hidden_norm, norm
        const scratch_io = try allocator.alloc(u8, 4 * 1024 * 1024);
        defer allocator.free(scratch_io);

        // Optional reusable BF16 staging buffer for load-time FP8/NVFP4 quantization (freed immediately on return)
        const max_quant_elems = @max(fc_rows * (NUM_TAP_LAYERS * H), (DFLASH2_INTERMEDIATE / tp) * H);
        const fp8_tmp_u16: ?[]u16 = if (use_fp8 or use_nvfp4) try allocator.alloc(u16, max_quant_elems) else null;
        defer if (fp8_tmp_u16) |b| allocator.free(b);

        try loadDraftRows(&store, try store.getRequired("fc.weight"), @as(usize, rank) * fc_rows, fc_rows, NUM_TAP_LAYERS * H, &sp.fc_w, fp8_tmp_u16);
        try store.readTensorFull(try store.getRequired("hidden_norm.weight"), sp.hidden_norm.asBytes());
        try store.readTensorFull(try store.getRequired("norm.weight"), sp.final_norm.asBytes());
        if (mode == .dspark) {
            // DSpark norms are zero-centered (1.0 + w)
            applyNormGainInPlace(sp.hidden_norm.asSlice(u16));
            applyNormGainInPlace(sp.final_norm.asSlice(u16));
        }

        if (mode == .dflash2) {
            const q_local = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM;
            const kv_local = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM;
            const inter_local = DFLASH2_INTERMEDIATE / tp;
            var name_buf: [128]u8 = undefined;

            if (use_fused) {
                sp.ctx_kv_stacked = DraftLinear.allocFmt(a, DRAFT_NUM_LAYERS * 2 * kv_local, H, lin_fmt);
                sp.ctx_kv_tmp = a.allocDefault(max_ctx_b * DRAFT_NUM_LAYERS * 2 * kv_local * 2);
                sp.qkv_tmp = a.allocDefault(draft_b * (q_local + 2 * kv_local) * 2);
                sp.gate_up_tmp = a.allocDefault(draft_b * 2 * inter_local * 2);
            }

            for (0..DRAFT_NUM_LAYERS) |l| {
                var lw = &sp.dflash2_layers[l];
                lw.input_layernorm = a.allocDefault(H * 2);
                lw.post_attn_layernorm = a.allocDefault(H * 2);
                lw.attn_conv_base = a.allocDefault(2 * 2 * H * 2);
                lw.attn_conv_proj = DraftLinear.allocFmt(a, DFLASH2_CONV_PROJ_DIM, H, conv_fmt);
                lw.mlp_conv_base = a.allocDefault(2 * 2 * H * 2);
                lw.mlp_conv_proj = DraftLinear.allocFmt(a, DFLASH2_CONV_PROJ_DIM, H, conv_fmt);
                if (use_fused) {
                    lw.qkv_proj = DraftLinear.allocFmt(a, q_local + 2 * kv_local, H, lin_fmt);
                    lw.q_proj = lw.qkv_proj.rowSlice(0, q_local, H);
                    lw.k_proj = lw.qkv_proj.rowSlice(q_local, kv_local, H);
                    lw.v_proj = lw.qkv_proj.rowSlice(q_local + kv_local, kv_local, H);
                } else {
                    lw.q_proj = DraftLinear.allocFmt(a, q_local, H, lin_fmt);
                    lw.k_proj = DraftLinear.allocFmt(a, kv_local, H, lin_fmt);
                    lw.v_proj = DraftLinear.allocFmt(a, kv_local, H, lin_fmt);
                }
                lw.q_norm = a.allocDefault(DFLASH2_HEAD_DIM * 2);
                lw.k_norm = a.allocDefault(DFLASH2_HEAD_DIM * 2);
                lw.o_proj = DraftLinear.allocFmt(a, H, q_local, lin_fmt);
                if (use_fused) {
                    lw.gate_up_proj = DraftLinear.allocFmt(a, 2 * inter_local, H, lin_fmt);
                    lw.gate_proj = lw.gate_up_proj.rowSlice(0, inter_local, H);
                    lw.up_proj = lw.gate_up_proj.rowSlice(inter_local, inter_local, H);
                } else {
                    lw.gate_proj = DraftLinear.allocFmt(a, inter_local, H, lin_fmt);
                    lw.up_proj = DraftLinear.allocFmt(a, inter_local, H, lin_fmt);
                }
                lw.down_proj = DraftLinear.allocFmt(a, H, inter_local, lin_fmt);
                lw.k_cache = a.allocDefault(num_draft_slots * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2);
                lw.v_cache = a.allocDefault(num_draft_slots * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2);
                if (num_draft_pool_pages > 0) {
                    const pool_bytes = @as(usize, num_draft_pool_pages) * (DFLASH2_KV_HEADS / tp) * 64 * DFLASH2_HEAD_DIM * 2;
                    lw.pool_k = a.allocDefault(pool_bytes);
                    lw.pool_v = a.allocDefault(pool_bytes);
                }

                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.input_layernorm.weight", .{l})), lw.input_layernorm.asBytes());
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l})), lw.post_attn_layernorm.asBytes());
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.attention_conv.base_kernel", .{l})), lw.attn_conv_base.asBytes());
                try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l})), 0, DFLASH2_CONV_PROJ_DIM, H, &lw.attn_conv_proj, fp8_tmp_u16);
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{l})), lw.mlp_conv_base.asBytes());
                try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})), 0, DFLASH2_CONV_PROJ_DIM, H, &lw.mlp_conv_proj, fp8_tmp_u16);

                if (use_fused) {
                    try loadDraftRowsAt(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l})), @as(usize, rank) * q_local, q_local, H, &lw.qkv_proj, 0, fp8_tmp_u16);
                    try loadDraftRowsAt(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, H, &lw.qkv_proj, q_local, fp8_tmp_u16);
                    try loadDraftRowsAt(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, H, &lw.qkv_proj, q_local + kv_local, fp8_tmp_u16);
                    // Simultaneously copy [K_l; V_l] row bands into stacked 5-layer ctx_kv_stacked at l * 2 * kv_local
                    if (use_nvfp4) {
                        const ppr = H / 2;
                        const gpr = H / constants.NVFP4_GROUP_SIZE;
                        const sr = q_local;
                        const dr = l * 2 * kv_local;
                        const nr = 2 * kv_local;
                        @memcpy(sp.ctx_kv_stacked.data.asBytes()[dr * ppr .. (dr + nr) * ppr], lw.qkv_proj.data.asConstBytes()[sr * ppr .. (sr + nr) * ppr]);
                        @memcpy(sp.ctx_kv_stacked.scale.asBytes()[dr * gpr .. (dr + nr) * gpr], lw.qkv_proj.scale.asConstBytes()[sr * gpr .. (sr + nr) * gpr]);
                        @memcpy(sp.ctx_kv_stacked.scale2.asSlice(f32)[dr .. dr + nr], lw.qkv_proj.scale2.asConstSlice(f32)[sr .. sr + nr]);
                    } else {
                        copyDraftLinearRows(
                            lw.qkv_proj.data.asConstBytes(),
                            lw.qkv_proj.scale.asConstSlice(f32),
                            sp.ctx_kv_stacked.data.asBytes(),
                            sp.ctx_kv_stacked.scale.asSlice(f32),
                            use_fp8,
                            q_local,
                            l * 2 * kv_local,
                            2 * kv_local,
                            H,
                        );
                    }
                } else {
                    try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l})), @as(usize, rank) * q_local, q_local, H, &lw.q_proj, fp8_tmp_u16);
                    try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, H, &lw.k_proj, fp8_tmp_u16);
                    try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, H, &lw.v_proj, fp8_tmp_u16);
                }
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l})), lw.q_norm.asBytes());
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l})), lw.k_norm.asBytes());
                try loadDraftStrided2D(
                    &store,
                    try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l})),
                    H,
                    H * 2,
                    @as(usize, rank) * q_local * 2,
                    q_local,
                    &lw.o_proj,
                    scratch_io,
                    fp8_tmp_u16,
                );
                if (use_fused) {
                    try loadDraftRowsAt(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, H, &lw.gate_up_proj, 0, fp8_tmp_u16);
                    try loadDraftRowsAt(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, H, &lw.gate_up_proj, inter_local, fp8_tmp_u16);
                } else {
                    try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, H, &lw.gate_proj, fp8_tmp_u16);
                    try loadDraftRows(&store, try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, H, &lw.up_proj, fp8_tmp_u16);
                }
                try loadDraftStrided2D(
                    &store,
                    try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l})),
                    H,
                    DFLASH2_INTERMEDIATE * 2,
                    @as(usize, rank) * inter_local * 2,
                    inter_local,
                    &lw.down_proj,
                    scratch_io,
                    fp8_tmp_u16,
                );
            }

            if (rank == 0) {
                sp.sel_hidden_proj = a.allocDefault(DFLASH2_SELECTOR_RANK * H * 2);
                sp.sel_pred_cb = a.allocDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2);
                sp.sel_succ_cb = a.allocDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2);
                try store.readTensorFull(try store.getRequired("candidate_selector.hidden_projection.weight"), sp.sel_hidden_proj.asBytes());
                try store.readTensorFull(try store.getRequired("candidate_selector.predecessor_codebook"), sp.sel_pred_cb.asBytes());
                try store.readTensorFull(try store.getRequired("candidate_selector.successor_codebook"), sp.sel_succ_cb.asBytes());
            }
        } else {
            // DSpark
            const q_local = (DSPARK_Q_HEADS / tp) * DSPARK_HEAD_DIM;
            const kv_local = (DSPARK_KV_HEADS / tp) * DSPARK_HEAD_DIM;
            const inter_local = DSPARK_INTERMEDIATE / tp;
            var name_buf: [128]u8 = undefined;
            const gate_tmp = try allocator.alloc(u16, H);
            defer allocator.free(gate_tmp);

            for (0..DRAFT_NUM_LAYERS) |l| {
                var lw = &sp.dspark_layers[l];
                lw.pre_qkv_norm = a.allocDefault(H * 2);
                lw.pre_ffn_norm = a.allocDefault(H * 2);
                lw.post_ffn_norm = a.allocDefault(H * 2);
                lw.add_attn_alpha = a.allocDefault(H * 4);
                lw.add_attn_beta = a.allocDefault(H * 4);
                lw.add_ffn_alpha = a.allocDefault(H * 4);
                lw.add_ffn_beta = a.allocDefault(H * 4);
                lw.q_proj = a.allocDefault(q_local * H * 2);
                lw.k_proj = a.allocDefault(kv_local * H * 2);
                lw.v_proj = a.allocDefault(kv_local * H * 2);
                lw.o_gate_proj = a.allocDefault(q_local * H * 2);
                lw.o_proj = a.allocDefault(H * q_local * 2);
                lw.gate_proj = a.allocDefault(inter_local * H * 2);
                lw.up_proj = a.allocDefault(inter_local * H * 2);
                lw.down_proj = a.allocDefault(H * inter_local * 2);
                lw.k_cache = a.allocDefault((DSPARK_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DSPARK_HEAD_DIM * 2);
                lw.v_cache = a.allocDefault((DSPARK_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DSPARK_HEAD_DIM * 2);

                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.pre_qkv_proj_norm.weight", .{l})), lw.pre_qkv_norm.asBytes());
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.pre_ffn_norm.weight", .{l})), lw.pre_ffn_norm.asBytes());
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.post_ffn_norm.weight", .{l})), lw.post_ffn_norm.asBytes());
                applyNormGainInPlace(lw.pre_qkv_norm.asSlice(u16));
                applyNormGainInPlace(lw.pre_ffn_norm.asSlice(u16));
                applyNormGainInPlace(lw.post_ffn_norm.asSlice(u16));

                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.add_attn.gate", .{l})), std.mem.sliceAsBytes(gate_tmp));
                fillGateCoeffs(gate_tmp, lw.add_attn_alpha.asSlice(f32), lw.add_attn_beta.asSlice(f32));
                try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.add_ffn.gate", .{l})), std.mem.sliceAsBytes(gate_tmp));
                fillGateCoeffs(gate_tmp, lw.add_ffn_alpha.asSlice(f32), lw.add_ffn_beta.asSlice(f32));

                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l})), @as(usize, rank) * q_local, q_local, lw.q_proj.asBytes());
                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, lw.k_proj.asBytes());
                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, lw.v_proj.asBytes());
                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.o_gate_proj.weight", .{l})), @as(usize, rank) * q_local, q_local, lw.o_gate_proj.asBytes());
                try store.readStrided2D(
                    try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l})),
                    0,
                    H,
                    H * 2,
                    @as(usize, rank) * q_local * 2,
                    q_local * 2,
                    lw.o_proj.asBytes(),
                    scratch_io,
                );
                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.feed_forward.gate_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, lw.gate_proj.asBytes());
                try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.feed_forward.up_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, lw.up_proj.asBytes());
                try store.readStrided2D(
                    try store.getRequired(fmtName(&name_buf, "layers.{d}.feed_forward.down_proj.weight", .{l})),
                    0,
                    H,
                    DSPARK_INTERMEDIATE * 2,
                    @as(usize, rank) * inter_local * 2,
                    inter_local * 2,
                    lw.down_proj.asBytes(),
                    scratch_io,
                );
            }

            sp.markov_w1 = a.allocDefault(constants.VOCAB_SIZE * DSPARK_MARKOV_RANK * 2);
            sp.markov_w2_local = a.allocDefault(v_local * DSPARK_MARKOV_RANK * 2);
            try store.readTensorFull(try store.getRequired("markov_head.markov_w1.weight"), sp.markov_w1.asBytes());
            try store.readRows(try store.getRequired("markov_head.markov_w2.weight"), @as(usize, rank) * v_local, v_local, sp.markov_w2_local.asBytes());
        }

        if (verbose) {
            std.debug.print("[spec] rank={d} mode={s} (draft_mode={s}, pld_hybrid={}) loaded {d:.2} GiB from '{s}'\n", .{
                rank,
                @tagName(mode),
                @tagName(draft_mode),
                enable_pld,
                @as(f64, @floatFromInt(sp.arena.?.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
                dir,
            });
        }
        return sp;
    }

    pub fn deinit(self: *Speculator, ctx: *metal.Context) void {
        self.pld.deinit();
        if (self.dk) |*d| d.deinit();
        if (self.lm_head_nvfp4_arena) |*la| la.deinit(ctx);
        if (self.lm_head_fp8_arena) |*la| la.deinit(ctx);
        if (self.arena) |*a| a.deinit(ctx);
    }

    /// Phase 14 Lever P14-L2: builds a lossless TP=1 full-vocab [202048, 8192] NVFP4 draft-only copy
    /// of target `lm_head` on Rank 0 (0.91 GiB total). When target `world_size == 2`, Rank 1 quantizes
    /// its [101024, 8192] shard and transfers it once over TB5 RDMA (< 60 ms) via `sendRank1LmHeadNvfp4`.
    pub fn initDraftLmNvfp4Tp1(
        self: *Speculator,
        ctx: *metal.Context,
        target_weights: *const weights_mod.ModelWeights,
        rdma: ?*rdma_mod.Rdma,
        target_world_size: u32,
        first_touch_ks: ?*const kernels_mod.KernelSet,
        verbose: bool,
    ) !void {
        if (self.mode != .dflash2) return;
        const V_total: usize = constants.VOCAB_SIZE;
        const V_local: usize = target_weights.lm_head.rows;
        const K: usize = target_weights.lm_head.cols;
        const ppr = K / 2;
        const gpr = K / constants.NVFP4_GROUP_SIZE;

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserveFmt(&plan, V_total, K, .nvfp4);
        var la = try GpuArena.initFromPlan(ctx, &plan);
        errdefer la.deinit(ctx);
        try la.commit(ctx);
        if (first_touch_ks) |ks| {
            try ctx.cmdBegin();
            try ctx.encBegin();
            for (0..la.num_slabs) |si| {
                ks.dispatchFirstTouchPages(ctx, la.slabs[si].base_gpu, la.slabs[si].capacity);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
        }
        const lin = DraftLinear.allocFmt(&la, V_total, K, .nvfp4);

        // Quantize / copy Rank 0's local rows [0 .. V_local)
        switch (target_weights.lm_head.format) {
            .bf16 => {
                weights_mod.quantizeBf16RowsToNvfp4PerRow(
                    target_weights.lm_head.data.asConstSlice(u16),
                    lin.data.asBytes()[0 .. V_local * ppr],
                    lin.scale.asBytes()[0 .. V_local * gpr],
                    lin.scale2.asSlice(f32)[0..V_local],
                    V_local,
                    K,
                );
            },
            .nvfp4 => {
                @memcpy(lin.data.asBytes()[0 .. V_local * ppr], target_weights.lm_head.data.asConstBytes()[0 .. V_local * ppr]);
                @memcpy(lin.scale.asBytes()[0 .. V_local * gpr], target_weights.lm_head.scale.asConstBytes()[0 .. V_local * gpr]);
                const s2_val = target_weights.lm_head.scale2.asConstSlice(f32)[0];
                @memset(lin.scale2.asSlice(f32)[0..V_local], s2_val);
            },
            .fp8 => return error.UnsupportedDraftLmFormat,
        }

        // Receive Rank 1's quantized [V_local .. 2*V_local) half once over RDMA!
        if (target_world_size == 2) {
            const r = rdma orelse return error.MissingRdma;
            const d_half = lin.data.asBytes()[V_local * ppr .. V_total * ppr];
            const s_half = lin.scale.asBytes()[V_local * gpr .. V_total * gpr];
            const s2_half = std.mem.sliceAsBytes(lin.scale2.asSlice(f32)[V_local..V_total]);
            try r.broadcast(d_half.ptr, d_half.len, 1);
            try r.broadcast(s_half.ptr, s_half.len, 1);
            try r.broadcast(s2_half.ptr, s2_half.len, 1);
        }

        self.lm_head_nvfp4 = lin;
        self.lm_head_nvfp4_arena = la;
        if (verbose) {
            std.debug.print("[spec] rank=0 built TP=1 full-vocab NVFP4 draft lm_head ({d}x{d}, {d:.2} GiB, 100% lossless)\n", .{
                V_total, K, @as(f64, @floatFromInt(la.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }

    /// Rank 1 partner for `initDraftLmNvfp4Tp1`: quantizes Rank 1's local lm_head half to NVFP4,
    /// sends it once to Rank 0 over TB5 RDMA, and frees all temporary host staging buffers immediately.
    pub fn sendRank1LmHeadNvfp4(
        allocator: Allocator,
        target_weights: *const weights_mod.ModelWeights,
        rdma: *rdma_mod.Rdma,
        verbose: bool,
    ) !void {
        const V_local: usize = target_weights.lm_head.rows;
        const K: usize = target_weights.lm_head.cols;
        const ppr = K / 2;
        const gpr = K / constants.NVFP4_GROUP_SIZE;

        const d_buf = try allocator.alloc(u8, V_local * ppr);
        defer allocator.free(d_buf);
        const s_buf = try allocator.alloc(u8, V_local * gpr);
        defer allocator.free(s_buf);
        const s2_buf = try allocator.alloc(f32, V_local);
        defer allocator.free(s2_buf);

        switch (target_weights.lm_head.format) {
            .bf16 => weights_mod.quantizeBf16RowsToNvfp4PerRow(
                target_weights.lm_head.data.asConstSlice(u16),
                d_buf,
                s_buf,
                s2_buf,
                V_local,
                K,
            ),
            .nvfp4 => {
                @memcpy(d_buf, target_weights.lm_head.data.asConstBytes()[0 .. V_local * ppr]);
                @memcpy(s_buf, target_weights.lm_head.scale.asConstBytes()[0 .. V_local * gpr]);
                @memset(s2_buf, target_weights.lm_head.scale2.asConstSlice(f32)[0]);
            },
            .fp8 => return error.UnsupportedDraftLmFormat,
        }

        try rdma.broadcast(d_buf.ptr, d_buf.len, 1);
        try rdma.broadcast(s_buf.ptr, s_buf.len, 1);
        const s2_bytes = std.mem.sliceAsBytes(s2_buf);
        try rdma.broadcast(s2_bytes.ptr, s2_bytes.len, 1);
        if (verbose) {
            std.debug.print("[spec] rank=1 sent NVFP4 draft lm_head shard ({d}x{d}) to rank=0 (0 GiB resident on rank=1)\n", .{ V_local, K });
        }
    }

    /// Phase 14 Lever P14-L2: builds a lossless TP=2 local-shard [V_local, 8192] NVFP4 draft-only
    /// copy of target `lm_head` (0.45 GiB/rank, 0 RDMA, 100% lossless!).
    pub fn initDraftLmNvfp4Local(
        self: *Speculator,
        ctx: *metal.Context,
        target_weights: *const weights_mod.ModelWeights,
        first_touch_ks: ?*const kernels_mod.KernelSet,
        verbose: bool,
    ) !void {
        if (self.mode != .dflash2) return;
        const V_local: usize = target_weights.lm_head.rows;
        const K: usize = target_weights.lm_head.cols;
        const ppr = K / 2;
        const gpr = K / constants.NVFP4_GROUP_SIZE;

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserveFmt(&plan, V_local, K, .nvfp4);
        var la = try GpuArena.initFromPlan(ctx, &plan);
        errdefer la.deinit(ctx);
        try la.commit(ctx);
        if (first_touch_ks) |ks| {
            try ctx.cmdBegin();
            try ctx.encBegin();
            for (0..la.num_slabs) |si| {
                ks.dispatchFirstTouchPages(ctx, la.slabs[si].base_gpu, la.slabs[si].capacity);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
        }
        const lin = DraftLinear.allocFmt(&la, V_local, K, .nvfp4);

        switch (target_weights.lm_head.format) {
            .bf16 => {
                weights_mod.quantizeBf16RowsToNvfp4PerRow(
                    target_weights.lm_head.data.asConstSlice(u16),
                    lin.data.asBytes()[0 .. V_local * ppr],
                    lin.scale.asBytes()[0 .. V_local * gpr],
                    lin.scale2.asSlice(f32)[0..V_local],
                    V_local,
                    K,
                );
            },
            .nvfp4 => {
                @memcpy(lin.data.asBytes()[0 .. V_local * ppr], target_weights.lm_head.data.asConstBytes()[0 .. V_local * ppr]);
                @memcpy(lin.scale.asBytes()[0 .. V_local * gpr], target_weights.lm_head.scale.asConstBytes()[0 .. V_local * gpr]);
                @memset(lin.scale2.asSlice(f32)[0..V_local], target_weights.lm_head.scale2.asConstSlice(f32)[0]);
            },
            .fp8 => return error.UnsupportedDraftLmFormat,
        }

        self.lm_head_nvfp4 = lin;
        self.lm_head_nvfp4_arena = la;
        if (verbose) {
            std.debug.print("[spec] rank={d} quantized draft-only NVFP4 lm_head ({d}x{d}, {d:.2} GiB, 100% lossless)\n", .{
                self.rank, V_local, K, @as(f64, @floatFromInt(la.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }

    /// Phase 8 Lever P8-L2: builds a lossless draft-only FP8 E4M3 copy of target BF16 `lm_head`
    /// (0.82 GiB/rank, used ONLY for DFlash2 proposal — target verification ALWAYS uses exact BF16!).
    pub fn initDraftLmFp8(self: *Speculator, ctx: *metal.Context, target_weights: *const weights_mod.ModelWeights, verbose: bool) !void {
        if (self.mode != .dflash2 or target_weights.lm_head.format != .bf16) return;
        const V: usize = target_weights.lm_head.rows;
        const K: usize = target_weights.lm_head.cols;
        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserve(&plan, V, K, true);
        var la = try GpuArena.initFromPlan(ctx, &plan);
        errdefer la.deinit(ctx);
        try la.commit(ctx);
        const lin = DraftLinear.alloc(&la, V, K, true);
        const src_u16 = target_weights.lm_head.data.asConstSlice(u16);
        weights_mod.quantizeBf16RowsToFp8(src_u16, lin.data.asBytes(), lin.scale.asSlice(f32), V, K);
        self.lm_head_fp8 = lin;
        self.lm_head_fp8_arena = la;
        if (verbose) {
            std.debug.print("[spec] rank={d} quantized draft-only FP8 lm_head ({d}x{d}, {d:.2} GiB, 100% lossless)\n", .{
                self.rank, V, K, @as(f64, @floatFromInt(la.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }

    fn dispatchDraftLmHead(
        self: *const Speculator,
        ks: *const kernels_mod.KernelSet,
        ctx: *metal.Context,
        target_weights: *const weights_mod.ModelWeights,
        pred_h_addr: u64,
        logits_addr: u64,
        lm_p: kernels_mod.LmHeadParams,
    ) void {
        if (self.lm_head_nvfp4.is_nvfp4) {
            var p = lm_p;
            p.group_size = 1; // per-row scale2[row]
            if (p.M == 1) {
                ks.dispatchLmHeadNvfp4B1(ctx, pred_h_addr, self.lm_head_nvfp4.data.gpu_addr, self.lm_head_nvfp4.scale.gpu_addr, self.lm_head_nvfp4.scale2.gpu_addr, logits_addr, p);
            } else if (p.M <= 3) {
                ks.dispatchLmHeadNvfp4(ctx, pred_h_addr, self.lm_head_nvfp4.data.gpu_addr, self.lm_head_nvfp4.scale.gpu_addr, self.lm_head_nvfp4.scale2.gpu_addr, logits_addr, p);
            } else if (p.M <= 16) {
                ks.dispatchLmHeadNvfp4Nax16(ctx, pred_h_addr, self.lm_head_nvfp4.data.gpu_addr, self.lm_head_nvfp4.scale.gpu_addr, self.lm_head_nvfp4.scale2.gpu_addr, logits_addr, p, true);
            } else {
                ks.dispatchLmHeadNvfp4Nax32(ctx, pred_h_addr, self.lm_head_nvfp4.data.gpu_addr, self.lm_head_nvfp4.scale.gpu_addr, self.lm_head_nvfp4.scale2.gpu_addr, logits_addr, p, true);
            }
            return;
        }
        if (self.lm_head_fp8.is_fp8 and lm_p.M >= 4 and (@as(usize, lm_p.M) * @as(usize, lm_p.K) * 2 <= self.half_act_buf.size)) {
            ks.dispatchLmHeadFp8Nax(ctx, pred_h_addr, self.half_act_buf.gpu_addr, self.lm_head_fp8.data.gpu_addr, self.lm_head_fp8.scale.gpu_addr, logits_addr, lm_p);
            return;
        }
        if (self.use_lm_head_nax and target_weights.lm_head.format == .bf16 and lm_p.M >= 4) {
            ks.dispatchLmHeadBf16Nax(ctx, pred_h_addr, target_weights.lm_head.data.gpu_addr, logits_addr, lm_p);
            return;
        }
        switch (target_weights.lm_head.format) {
            .bf16 => ks.dispatchLmHeadBf16(ctx, pred_h_addr, target_weights.lm_head.data.gpu_addr, logits_addr, lm_p),
            .fp8 => ks.dispatchLmHeadFp8(ctx, pred_h_addr, target_weights.lm_head.data.gpu_addr, target_weights.lm_head.scale.gpu_addr, logits_addr, lm_p),
            .nvfp4 => ks.dispatchLmHeadNvfp4(ctx, pred_h_addr, target_weights.lm_head.data.gpu_addr, target_weights.lm_head.scale.gpu_addr, target_weights.lm_head.scale2.gpu_addr, logits_addr, lm_p),
        }
    }

    pub inline fn effectiveSlot(self: *const Speculator, slot_id: u32) usize {
        return if (self.num_draft_slots > 1) @min(@as(usize, slot_id), self.num_draft_slots - 1) else 0;
    }

    pub inline fn dflash2SlotStrideBytes(self: *const Speculator) u64 {
        const hk_local: u64 = @intCast(DFLASH2_KV_HEADS / self.world_size);
        return hk_local * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2;
    }

    pub inline fn dflash2KCacheAddr(self: *const Speculator, layer: usize, slot_id: u32) u64 {
        const s = self.effectiveSlot(slot_id);
        return self.dflash2_layers[layer].k_cache.gpu_addr + @as(u64, s) * self.dflash2SlotStrideBytes();
    }

    pub inline fn dflash2VCacheAddr(self: *const Speculator, layer: usize, slot_id: u32) u64 {
        const s = self.effectiveSlot(slot_id);
        return self.dflash2_layers[layer].v_cache.gpu_addr + @as(u64, s) * self.dflash2SlotStrideBytes();
    }

    pub fn resetKv(self: *Speculator) void {
        self.ctx_len = 0;
        self.valid_start = 0;
        self.has_ctx = false;
        self.slot_ctx_len = @splat(0);
        self.slot_valid_start = @splat(0);
        self.slot_has_ctx = @splat(false);
        self.pld.reset();
    }

    pub fn resetSlotKv(self: *Speculator, slot_id: u32) void {
        const s = self.effectiveSlot(slot_id);
        self.slot_ctx_len[s] = 0;
        self.slot_valid_start[s] = 0;
        self.slot_has_ctx[s] = false;
        if (s == 0) {
            self.ctx_len = 0;
            self.valid_start = 0;
            self.has_ctx = false;
        }
    }

    pub fn setSlotRange(self: *Speculator, slot_id: u32, valid_start: usize, ctx_len: usize) void {
        const s = self.effectiveSlot(slot_id);
        self.slot_valid_start[s] = valid_start;
        self.slot_ctx_len[s] = ctx_len;
        self.slot_has_ctx[s] = ctx_len > valid_start;
        if (s == 0) {
            self.valid_start = valid_start;
            self.ctx_len = ctx_len;
            self.has_ctx = self.slot_has_ctx[s];
        }
    }

    /// Updates monotonic draft ring validity after writing positions `[pos_offset .. pos_offset + n_tok)`.
    pub fn recordIngestRange(self: *Speculator, pos_offset: usize, n_tok: usize) void {
        self.recordSlotIngestRange(0, pos_offset, n_tok);
    }

    pub fn recordSlotIngestRange(self: *Speculator, slot_id: u32, pos_offset: usize, n_tok: usize) void {
        const s = self.effectiveSlot(slot_id);
        const end_pos = pos_offset + n_tok;
        if (n_tok > 0) {
            if (!self.slot_has_ctx[s] or pos_offset > self.slot_ctx_len[s]) {
                self.slot_valid_start[s] = pos_offset;
                self.slot_has_ctx[s] = true;
            }
            if (end_pos > DRAFT_KV_CAPACITY) {
                self.slot_valid_start[s] = @max(self.slot_valid_start[s], end_pos - DRAFT_KV_CAPACITY);
            }
        }
        self.slot_ctx_len[s] = end_pos;
        if (s == 0) {
            self.valid_start = self.slot_valid_start[0];
            self.ctx_len = self.slot_ctx_len[0];
            self.has_ctx = self.slot_has_ctx[0];
        }
    }

    /// Returns true iff all draft KV ring entries needed for resuming a prompt of length `prompt_len`
    /// at prefix hit `hit_toks` are genuinely populated and uncorrupted.
    pub fn isPrefixIntact(self: *const Speculator, hit_toks: usize, prompt_len: usize) bool {
        return self.isSlotPrefixIntact(0, hit_toks, prompt_len);
    }

    pub fn isSlotPrefixIntact(self: *const Speculator, slot_id: u32, hit_toks: usize, prompt_len: usize) bool {
        const s = self.effectiveSlot(slot_id);
        const has = if (s == 0) (self.has_ctx or self.slot_has_ctx[0]) else self.slot_has_ctx[s];
        const clen = if (s == 0 and self.ctx_len > 0) self.ctx_len else self.slot_ctx_len[s];
        const vstart = if (s == 0 and self.valid_start > self.slot_valid_start[0]) self.valid_start else self.slot_valid_start[s];
        if (!has or clen < hit_toks) return false;
        const draft_slack: usize = DRAFT_KV_CAPACITY - DRAFT_SWA_WINDOW;
        if (clen - hit_toks > draft_slack) return false;
        const min_needed: usize = if (prompt_len + 1 > DRAFT_SWA_WINDOW)
            (prompt_len + 1 - DRAFT_SWA_WINDOW)
        else
            0;
        if (min_needed < hit_toks) {
            if (vstart > min_needed) return false;
            if (clen > DRAFT_KV_CAPACITY and (clen - DRAFT_KV_CAPACITY) > min_needed) return false;
        }
        return true;
    }

    /// P7-L7: Copy a batch of 64-tok DFlash2 KV pages between `slot_id`'s SWA ring and the
    /// RadixDraftCache GPU pool across all 5 DFlash2 layers in ONE Metal command buffer (<0.15 ms!).
    /// `direction == 0`: save ring -> pool; `direction == 1`: restore pool -> ring.
    pub fn copyDraftPagesLocked(
        self: *Speculator,
        ctx: *metal.Context,
        slot_id: u32,
        direction: u32,
        ring_positions: []const u32,
        draft_page_ids: []const u32,
    ) !void {
        if (self.mode != .dflash2 or self.num_draft_pool_pages == 0 or ring_positions.len == 0) return;
        tiger.assertEq(usize, ring_positions.len, draft_page_ids.len, "copyDraftPagesLocked len mismatch");
        const dk = &(self.dk orelse return);
        const hk_local: u32 = DFLASH2_KV_HEADS / self.world_size;

        try ctx.cmdBegin();
        try ctx.encBegin();
        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.dflash2_layers[l];
            const rk = self.dflash2KCacheAddr(l, slot_id);
            const rv = self.dflash2VCacheAddr(l, slot_id);
            for (ring_positions, draft_page_ids) |rpos, dpid| {
                dk.dispatchKvCopyPage(ctx, rk, rv, lw.pool_k.gpu_addr, lw.pool_v.gpu_addr, .{
                    .HK = hk_local,
                    .ring_cap = DRAFT_KV_CAPACITY,
                    .ring_pos = rpos,
                    .draft_page_id = dpid,
                    .direction = direction,
                });
            }
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }

    pub fn tapSlotForLayer(self: *const Speculator, layer: usize) ?u32 {
        if (self.tap_mask == 0 or ((self.tap_mask >> @intCast(layer)) & 1) == 0) return null;
        for (self.tap_layers, 0..) |l, idx| {
            if (l == layer) return @intCast(idx);
        }
        return null;
    }

    /// Converts shared BF16 activations into `self.half_act_buf` ONCE before back-to-back
    /// sibling FP8 NAX projections (Q/K/V, gate/up, multi-layer ctx K/V) — zero GPU data race!
    fn prepareSharedFp16(
        self: *const Speculator,
        ks: *const kernels_mod.KernelSet,
        ctx: *metal.Context,
        x_bf16_addr: u64,
        M: u32,
        K: u32,
    ) bool {
        if (self.draft_mode != .fp8 or self.mode != .dflash2 or M < 4) return false;
        if (@as(usize, M) * @as(usize, K) * 2 > self.half_act_buf.size) return false;
        ks.dispatchBf16ToFp16(ctx, x_bf16_addr, self.half_act_buf.gpu_addr, M * K);
        ctx.barrier();
        return true;
    }

    /// Dispatches a sibling projection reading pre-converted `self.half_act_buf` when `fp16_ready` is true.
    fn dispatchDraftLinearSharedX(
        self: *const Speculator,
        ks: *const kernels_mod.KernelSet,
        ctx: *metal.Context,
        x_bf16_addr: u64,
        fp16_ready: bool,
        w: *const DraftLinear,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (w.is_nvfp4) {
            if (M == 1) {
                ks.dispatchGemvNvfp4B1(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, N, K, true);
            } else if (M <= 8) {
                ks.dispatchGemvNvfp4Mb(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 16) {
                ks.dispatchGemmNvfp4Nax16x32(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 32) {
                ks.dispatchGemmNvfp4Nax32x32(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 63) {
                ks.dispatchGemmNvfp4Nax32x64(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else {
                ks.dispatchGemmNvfp4Nax(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            }
        } else if (w.is_fp8) {
            if (fp16_ready and M >= 64) {
                ks.dispatchGemmFp8NaxFp16In(ctx, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
            } else if (fp16_ready and M >= 17) {
                ks.dispatchGemmFp8Nax32x32Fp16In(ctx, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
            } else if (fp16_ready and M >= 4) {
                ks.dispatchGemmFp8NaxSmallFp16In(ctx, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
            } else if (M == 1) {
                ks.dispatchGemvFp8B1(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, N, K, 0);
            } else {
                ks.dispatchGemvFp8Mb(ctx, x_bf16_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K, 0);
            }
        } else {
            self.dispatchDraftLinear(ks, ctx, x_bf16_addr, w.data.gpu_addr, y_addr, M, N, K);
        }
    }

    /// Dispatches linear GEMV or NAX GEMM depending on batch size (auto-chunks FP8 NAX for wide K like fc_w!).
    fn dispatchDraftLinearW(
        self: *const Speculator,
        ks: *const kernels_mod.KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w: *const DraftLinear,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (w.is_nvfp4) {
            if (M == 1) {
                ks.dispatchGemvNvfp4B1(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, N, K, true);
            } else if (M <= 8) {
                ks.dispatchGemvNvfp4Mb(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 16) {
                ks.dispatchGemmNvfp4Nax16x32(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 32) {
                ks.dispatchGemmNvfp4Nax32x32(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else if (M <= 63) {
                ks.dispatchGemmNvfp4Nax32x64(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            } else {
                ks.dispatchGemmNvfp4Nax(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, y_addr, M, N, K, true);
            }
        } else if (w.is_fp8) {
            const row_bytes: usize = @as(usize, K) * 2;
            if (M >= 4 and self.half_act_buf.size >= row_bytes * 4) {
                if (@as(usize, M) * row_bytes <= self.half_act_buf.size) {
                    if (M >= 64) {
                        ks.dispatchGemmFp8Nax(ctx, x_addr, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
                    } else if (M >= 17) {
                        ks.dispatchGemmFp8Nax32x32(ctx, x_addr, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
                    } else {
                        ks.dispatchGemmFp8NaxSmall(ctx, x_addr, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K);
                    }
                    return;
                }
                // Row-chunked HW FP8 NAX when M * K * 2 > half_act_buf.size (e.g. prefill fc_w [1024, 40960])
                const max_rows_raw: u32 = @intCast(self.half_act_buf.size / row_bytes);
                const chunk_rows: u32 = if (max_rows_raw >= 16) (max_rows_raw & ~@as(u32, 15)) else max_rows_raw;
                var m_off: u32 = 0;
                while (m_off < M) {
                    const mc = @min(chunk_rows, M - m_off);
                    const x_sub = x_addr + @as(u64, m_off) * @as(u64, K) * 2;
                    const y_sub = y_addr + @as(u64, m_off) * @as(u64, N) * 2;
                    if (m_off > 0) ctx.barrier();
                    if (mc >= 16) {
                        ks.dispatchGemmFp8Nax(ctx, x_sub, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_sub, mc, N, K);
                    } else if (mc >= 4) {
                        ks.dispatchGemmFp8NaxSmall(ctx, x_sub, self.half_act_buf.gpu_addr, w.data.gpu_addr, w.scale.gpu_addr, y_sub, mc, N, K);
                    } else if (mc == 1) {
                        ks.dispatchGemvFp8B1(ctx, x_sub, w.data.gpu_addr, w.scale.gpu_addr, y_sub, N, K, 0);
                    } else {
                        ks.dispatchGemvFp8Mb(ctx, x_sub, w.data.gpu_addr, w.scale.gpu_addr, y_sub, mc, N, K, 0);
                    }
                    m_off += mc;
                }
                return;
            }
            if (M == 1) {
                ks.dispatchGemvFp8B1(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, N, K, 0);
            } else {
                ks.dispatchGemvFp8Mb(ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, y_addr, M, N, K, 0);
            }
        } else {
            self.dispatchDraftLinear(ks, ctx, x_addr, w.data.gpu_addr, y_addr, M, N, K);
        }
    }

    fn dispatchDraftLinear(
        self: *const Speculator,
        ks: *const kernels_mod.KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (M >= 16) {
            ks.dispatchGemmBf16Nax(ctx, x_addr, w_addr, y_addr, M, N, K);
        } else if (self.use_small_nax and M >= 4) {
            ks.dispatchGemmBf16NaxSmall(ctx, x_addr, w_addr, y_addr, M, N, K);
        } else if (self.use_small_nax and M >= 2) {
            ks.dispatchGemvBf16Mb(ctx, x_addr, w_addr, y_addr, M, N, K);
        } else {
            ks.dispatchGemvBf16(ctx, x_addr, w_addr, y_addr, M, N, K);
        }
    }

    /// Ingests `n_tok` verified target hidden-state rows from `self.tap_buf[row_start .. row_start + n_tok]`
    /// into the draft's 5-layer SWA-2048 ring KV cache at positions `[pos_offset .. pos_offset + n_tok)`.
    /// Runs in exact SPMD lockstep on both Rank 0 and Rank 1!
    pub fn ingestContext(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        row_start: usize,
        n_tok: usize,
        pos_offset: usize,
    ) !void {
        return self.ingestContextForSlot(0, ctx, ks, rdma, row_start, n_tok, pos_offset);
    }

    pub fn ingestContextForSlot(
        self: *Speculator,
        slot_id: u32,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        row_start: usize,
        n_tok: usize,
        pos_offset: usize,
    ) !void {
        if (self.mode == .pld or n_tok == 0) {
            self.recordSlotIngestRange(slot_id, pos_offset, n_tok);
            return;
        }
        const dk = &(self.dk orelse return);
        const H: u32 = @intCast(constants.HIDDEN_SIZE);
        const tp: u32 = self.world_size;
        const fc_rows: u32 = H / tp;
        const n_u32: u32 = @intCast(n_tok);
        const tap_src_addr = self.tap_buf.gpu_addr + @as(u64, row_start * NUM_TAP_LAYERS * constants.HIDDEN_SIZE * 2);

        // 1. TP row-sharded fc: [n_tok, 40960] @ [fc_rows, 40960]^T -> ctx_fc_part [n_tok, fc_rows]
        try ctx.cmdBegin();
        try ctx.encBegin();
        const fc_dst = if (tp == 2) self.ctx_fc_part.gpu_addr else self.ctx_fc_full.gpu_addr;
        self.dispatchDraftLinearW(ks, ctx, tap_src_addr, &self.fc_w, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);

        // AllGather [n_tok, 4096] per rank -> [n_tok, 8192] when TP=2; TP=1 stays in ONE fused CB!
        if (tp == 2) {
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            const r = rdma orelse return error.MissingRdma;
            try r.allGatherInterleaveBf16(self.ctx_fc_part.asConstSlice(u16).ptr, self.ctx_fc_full.asSlice(u16).ptr, n_tok, fc_rows);
            try ctx.cmdBegin();
            try ctx.encBegin();
        } else {
            ctx.barrier();
        }

        // 2. hidden_norm + project (K_ctx, V_ctx) for all 5 draft layers into draft KV ring cache!
        ks.dispatchRmsNormBf16(ctx, self.ctx_fc_full.gpu_addr, self.hidden_norm.gpu_addr, self.ctx_hidden.gpu_addr, n_u32, H, constants.RMS_NORM_EPS);
        ctx.barrier();

        if (self.mode == .dflash2) {
            const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
            const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4
            const hq_local: u32 = DFLASH2_Q_HEADS / tp; // 32
            // Convert ctx_hidden BF16->FP16 ONCE for all 5 layers' K/V projections (zero half_act_buf race!)
            const ctx_fp16 = self.prepareSharedFp16(ks, ctx, self.ctx_hidden.gpu_addr, n_u32, H);
            if (self.fused_weights) {
                // P7-L3: 1 stacked 5-layer [K_0; V_0; ...; K_4; V_4] GEMM + 5 parallel scatters (10 GEMMs -> 1!)
                self.dispatchDraftLinearSharedX(ks, ctx, self.ctx_hidden.gpu_addr, ctx_fp16, &self.ctx_kv_stacked, self.ctx_kv_tmp.gpu_addr, n_u32, @as(u32, DRAFT_NUM_LAYERS) * 2 * kv_local, H);
                ctx.barrier();
                for (0..DRAFT_NUM_LAYERS) |l| {
                    const lw = &self.dflash2_layers[l];
                    dk.dispatchScatterStackedCtxKvLayer(ctx, self.ctx_kv_tmp.gpu_addr, lw.k_norm.gpu_addr, self.dflash2KCacheAddr(l, slot_id), self.dflash2VCacheAddr(l, slot_id), .{
                        .B = n_u32,
                        .HK = hk_local,
                        .pos_offset = @intCast(pos_offset),
                        .layer_idx = @intCast(l),
                    });
                }
            } else {
                for (0..DRAFT_NUM_LAYERS) |l| {
                    const lw = &self.dflash2_layers[l];
                    self.dispatchDraftLinearSharedX(ks, ctx, self.ctx_hidden.gpu_addr, ctx_fp16, &lw.k_proj, self.ctx_k_tmp.gpu_addr, n_u32, kv_local, H);
                    self.dispatchDraftLinearSharedX(ks, ctx, self.ctx_hidden.gpu_addr, ctx_fp16, &lw.v_proj, self.ctx_v_tmp.gpu_addr, n_u32, kv_local, H);
                    ctx.barrier();
                    dk.dispatchQwen3QkRope(ctx, self.dummy_zero.gpu_addr, self.ctx_k_tmp.gpu_addr, self.ctx_v_tmp.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, self.dflash2KCacheAddr(l, slot_id), self.dflash2VCacheAddr(l, slot_id), .{
                        .B = n_u32,
                        .HQ = hq_local,
                        .HK = hk_local,
                        .D = DFLASH2_HEAD_DIM,
                        .pos_offset = @intCast(pos_offset),
                        .mode = 0,
                    });
                    ctx.barrier();
                }
            }
        } else {
            // DSpark: official vLLM `_project_muse_context_kv` applies EACH layer's `pre_qkv_proj_norm(hidden_norm(fc(ctx)))`!
            const kv_local: u32 = (DSPARK_KV_HEADS / tp) * DSPARK_HEAD_DIM; // 512
            const hk_local: u32 = DSPARK_KV_HEADS / tp; // 8
            const hq_local: u32 = DSPARK_Q_HEADS / tp; // 64
            for (0..DRAFT_NUM_LAYERS) |l| {
                const lw = &self.dspark_layers[l];
                // Reuse ctx_fc_full as per-layer pre_qkv_proj_norm(ctx_hidden) buffer
                ks.dispatchRmsNormBf16(ctx, self.ctx_hidden.gpu_addr, lw.pre_qkv_norm.gpu_addr, self.ctx_fc_full.gpu_addr, n_u32, H, constants.RMS_NORM_EPS);
                ctx.barrier();
                self.dispatchDraftLinear(ks, ctx, self.ctx_fc_full.gpu_addr, lw.k_proj.gpu_addr, self.ctx_k_tmp.gpu_addr, n_u32, kv_local, H);
                self.dispatchDraftLinear(ks, ctx, self.ctx_fc_full.gpu_addr, lw.v_proj.gpu_addr, self.ctx_v_tmp.gpu_addr, n_u32, kv_local, H);
                ctx.barrier();
                dk.dispatchDSparkQkRope(ctx, self.dummy_zero.gpu_addr, self.ctx_k_tmp.gpu_addr, self.ctx_v_tmp.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, .{
                    .B = n_u32,
                    .HQ = hq_local,
                    .HK = hk_local,
                    .D = DSPARK_HEAD_DIM,
                    .pos_offset = @intCast(pos_offset),
                    .mode = 0,
                    .query_scale = constants.QK_SCALE_FACTOR,
                });
                ctx.barrier();
            }
        }

        ctx.encEnd();
        try ctx.submitAndWaitFast();
        self.recordSlotIngestRange(slot_id, pos_offset, n_tok);
    }

    /// Phase 8 Lever P8-L1: Batched multi-slot DFlash2 context ingest!
    /// Gathers `n_tok` (`<= 32`) accepted rows across up to 4 concurrent slots from `self.tap_buf`,
    /// runs ONE `fc` + ONE AllGather + ONE `hidden_norm` + ONE stacked 5-layer KV GEMM,
    /// and scatters each row to its exact `(row_slots[i], row_pos[i])` SWA ring slot!
    pub fn ingestContextBatched(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        src_tap_rows: []const u32,
        row_slots: []const u32,
        row_pos: []const u32,
    ) !void {
        const n_tok = src_tap_rows.len;
        if (self.mode != .dflash2 or !self.fused_weights or n_tok == 0) return;
        tiger.assertAlways(n_tok <= MAX_DRAFT_BATCH, "ingestContextBatched n_tok <= MAX_DRAFT_BATCH");
        const dk = &(self.dk orelse return);
        const H: u32 = @intCast(constants.HIDDEN_SIZE);
        const tp: u32 = self.world_size;
        const fc_rows: u32 = H / tp;
        const n_u32: u32 = @intCast(n_tok);

        var gather_p = DraftGatherTapParams{ .B = n_u32 };
        for (0..n_tok) |i| gather_p.src_rows[i] = src_tap_rows[i];

        try ctx.cmdBegin();
        try ctx.encBegin();
        dk.dispatchGatherTapRows(ctx, self.tap_buf.gpu_addr, self.tap_gather_buf.gpu_addr, gather_p);
        ctx.barrier();
        const fc_dst = if (tp == 2) self.ctx_fc_part.gpu_addr else self.ctx_fc_full.gpu_addr;
        self.dispatchDraftLinearW(ks, ctx, self.tap_gather_buf.gpu_addr, &self.fc_w, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);

        if (tp == 2) {
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            const r = rdma orelse return error.MissingRdma;
            try r.allGatherInterleaveBf16(self.ctx_fc_part.asConstSlice(u16).ptr, self.ctx_fc_full.asSlice(u16).ptr, n_tok, fc_rows);
            try ctx.cmdBegin();
            try ctx.encBegin();
        } else {
            ctx.barrier();
        }

        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512 or 1024
        const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4 or 8

        ks.dispatchRmsNormBf16(ctx, self.ctx_fc_full.gpu_addr, self.hidden_norm.gpu_addr, self.ctx_hidden.gpu_addr, n_u32, H, constants.RMS_NORM_EPS);
        ctx.barrier();
        const ctx_fp16 = self.prepareSharedFp16(ks, ctx, self.ctx_hidden.gpu_addr, n_u32, H);
        self.dispatchDraftLinearSharedX(ks, ctx, self.ctx_hidden.gpu_addr, ctx_fp16, &self.ctx_kv_stacked, self.ctx_kv_tmp.gpu_addr, n_u32, @as(u32, DRAFT_NUM_LAYERS) * 2 * kv_local, H);
        ctx.barrier();

        var sc_p = DraftBatchedScatterCtxParams{
            .B = n_u32,
            .HK = hk_local,
            .layer_idx = 0,
        };
        for (0..n_tok) |i| {
            sc_p.row_slots[i] = @intCast(self.effectiveSlot(row_slots[i]));
            sc_p.row_pos[i] = row_pos[i];
        }
        for (0..DRAFT_NUM_LAYERS) |l| {
            sc_p.layer_idx = @intCast(l);
            const lw = &self.dflash2_layers[l];
            dk.dispatchScatterStackedCtxKvLayerBatched(ctx, self.ctx_kv_tmp.gpu_addr, lw.k_norm.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, sc_p);
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..n_tok) |i| {
            self.recordSlotIngestRange(row_slots[i], row_pos[i], 1);
        }
    }

    /// Phase 8 Lever P8-L1: Batched multi-slot DFlash2 draft proposal (`N = 2..4` concurrent slots in ONE GPU pass!).
    /// Reads the 2.67 GiB DFlash2 weights and lm_head ONCE across all active slots (`B = N * 8 <= 32`),
    /// then runs per-slot CandidateSelector walks on Rank 0!
    pub fn proposeDFlash2BatchedLocked(
        self: *Speculator,
        slot_ids: []const u32,
        anchors: []const u32,
        num_draft: usize,
        temps: []const f32,
        rngs: anytype,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        out_props: []DraftProposal,
    ) !void {
        const N = slot_ids.len;
        if (N == 0) return;
        tiger.assertAlways(N <= MAX_DRAFT_SLOTS and self.mode == .dflash2 and self.fused_weights, "proposeDFlash2BatchedLocked invariants");
        const dk = &(self.dk orelse return);
        const H: u32 = @intCast(constants.HIDDEN_SIZE);
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const K = @min(num_draft, MAX_DRAFT_TOKENS);
        if (K == 0) {
            for (0..N) |i| out_props[i] = .{};
            return;
        }

        const B: u32 = @intCast(N * DFLASH2_BLOCK_SIZE); // 16, 24, or 32
        const q_local: u32 = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
        const hq_local: u32 = DFLASH2_Q_HEADS / tp; // 32
        const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4
        const inter_local: u32 = DFLASH2_INTERMEDIATE / tp; // 14336

        var eff_slots: [4]u32 = @splat(0);
        var ctx_lens: [4]u32 = @splat(0);
        const tids = self.tok_ids.asSlice(u32);
        for (0..N) |blk| {
            const s = self.effectiveSlot(slot_ids[blk]);
            eff_slots[blk] = @intCast(s);
            const cur_len: usize = if (s == 0 and self.ctx_len > 0) self.ctx_len else self.slot_ctx_len[s];
            ctx_lens[blk] = @intCast(cur_len);
            const base = blk * DFLASH2_BLOCK_SIZE;
            tids[base] = anchors[blk];
            for (1..DFLASH2_BLOCK_SIZE) |j| tids[base + j] = DFLASH2_MASK_TOKEN_ID;
        }

        const prof = self.profile;
        if (prof) self.prof_calls += 1;
        var pt: u64 = if (prof) draftNowNs() else 0;

        try ctx.cmdBegin();
        try ctx.encBegin();
        dk.dispatchEmbedRaw(ctx, self.tok_ids.gpu_addr, target_weights.embed_tokens.gpu_addr, self.h_buf.gpu_addr, B);
        ctx.barrier();

        const qk_p = DraftBatchedQkRopeParams{
            .num_blocks = @intCast(N),
            .HQ = hq_local,
            .HK = hk_local,
            .ctx_lens = ctx_lens,
        };
        const attn_p = DraftBatchedAttnParams{
            .num_blocks = @intCast(N),
            .HQ = hq_local,
            .HK = hk_local,
            .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
            .slot_ids = eff_slots,
            .ctx_lens = ctx_lens,
        };

        const draft_ar_bytes = @as(usize, B) * constants.HIDDEN_SIZE * 2;
        const use_draft_pp = if (rdma) |r| (draft_ar_bytes <= r.streamMaxBytes()) else false;
        if (use_draft_pp) {
            try rdma.?.streamBeginDual(draft_ar_bytes, draft_ar_bytes);
        }

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.dflash2_layers[l];
            if (l == 0) {
                dk.dispatchRmsNormAdd(ctx, self.h_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, false);
                ctx.barrier();
            } else {
                const prev = &self.dflash2_layers[l - 1];
                dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, prev.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
                ctx.barrier();
            }

            self.dispatchDraftLinearW(ks, ctx, self.norm_buf.gpu_addr, &lw.attn_conv_proj, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.conv_out_buf.gpu_addr, &lw.qkv_proj, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            ctx.barrier();
            dk.dispatchSplitQkvQkRopeBatched(ctx, self.qkv_tmp.gpu_addr, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, qk_p);
            ctx.barrier();

            var max_batched_ctx: u32 = 0;
            for (0..N) |blk_i| {
                if (ctx_lens[blk_i] > max_batched_ctx) max_batched_ctx = ctx_lens[blk_i];
            }
            if (max_batched_ctx >= 128 and !self.attn_part_o.isEmpty()) {
                dk.dispatchQwen3AttnBatchedNax(ctx, self.q_buf.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_part_o.gpu_addr, self.attn_part_ml.gpu_addr, self.attn_out.gpu_addr, attn_p, 8);
            } else {
                dk.dispatchQwen3AttnBatched(ctx, self.q_buf.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_out.gpu_addr, attn_p);
            }
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.attn_out.gpu_addr, &lw.o_proj, self.branch_buf.gpu_addr, B, H, q_local);
            if (rdma) |r| {
                ctx.encEnd();
                try ctx.submitAndWaitFast();
                if (prof) {
                    const n1 = draftNowNs();
                    self.prof_attn_cb_ns += n1 - pt;
                    pt = n1;
                }
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_draft_pp) {
                    try r.streamAllReduceSumBf16(0, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
                if (prof) {
                    const n2 = draftNowNs();
                    self.prof_attn_rdma_ns += n2 - pt;
                    pt = n2;
                }
                try ctx.cmdBegin();
                try ctx.encBegin();
            } else {
                ctx.barrier();
            }
            dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.post_attn_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.norm_buf.gpu_addr, &lw.mlp_conv_proj, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.mlp_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.conv_out_buf.gpu_addr, &lw.gate_up_proj, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            ctx.barrier();
            dk.dispatchSwigluFused(ctx, self.gate_up_tmp.gpu_addr, self.mlp_mid.gpu_addr, B, inter_local);
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.mlp_mid.gpu_addr, &lw.down_proj, self.branch_buf.gpu_addr, B, H, inter_local);
            if (rdma) |r| {
                ctx.encEnd();
                try ctx.submitAndWaitFast();
                if (prof) {
                    const n1 = draftNowNs();
                    self.prof_mlp_cb_ns += n1 - pt;
                    pt = n1;
                }
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_draft_pp) {
                    try r.streamAllReduceSumBf16(1, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
                if (prof) {
                    const n2 = draftNowNs();
                    self.prof_mlp_rdma_ns += n2 - pt;
                    pt = n2;
                }
                try ctx.cmdBegin();
                try ctx.encBegin();
            } else {
                ctx.barrier();
            }
        }

        const last = &self.dflash2_layers[DRAFT_NUM_LAYERS - 1];
        dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, last.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, self.final_norm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
        ctx.barrier();

        const total_pred: u32 = @intCast(N * K);
        dk.dispatchGatherPredRows(ctx, self.norm_buf.gpu_addr, self.pred_h_buf.gpu_addr, .{
            .num_blocks = @intCast(N),
            .K = @intCast(K),
        });
        ctx.barrier();

        const lm_p = kernels_mod.LmHeadParams{
            .M = total_pred,
            .V_local = v_local,
            .K = H,
            .group_size = 0,
            .output_multiplier = constants.OUTPUT_MULTIPLIER,
            .softcap = constants.FINAL_LOGIT_SOFTCAP,
        };
        self.dispatchDraftLmHead(ks, ctx, target_weights, self.pred_h_buf.gpu_addr, self.base_logits.gpu_addr, lm_p);
        if (self.rank == 0) {
            self.dispatchDraftLinear(ks, ctx, self.pred_h_buf.gpu_addr, self.sel_hidden_proj.gpu_addr, self.sel_hidden_out.gpu_addr, total_pred, @intCast(DFLASH2_SELECTOR_RANK), H);
        }
        ctx.barrier();

        ks.dispatchTopKReduceLocal(ctx, self.base_logits.gpu_addr, self.topk_local.gpu_addr, .{
            .M = total_pred,
            .V_local = v_local,
            .vocab_offset = self.rank * v_local,
            .k_out = @as(u32, @intCast(DFLASH2_SELECTOR_TOP_K)) | 0x80000000,
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var peer_topk: [MAX_DRAFT_PRED_BATCH]kernels_mod.LocalTopKOutput = undefined;
        if (rdma) |r| {
            try r.exchange(self.topk_local.host_ptr, @ptrCast(&peer_topk), @as(usize, total_pred) * @sizeOf(kernels_mod.LocalTopKOutput));
        }
        if (self.rank != 0) return;

        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        const g_all = self.sel_hidden_out.asConstSlice(u16);
        const pred_cb = self.sel_pred_cb.asConstSlice(u16);
        const succ_cb = self.sel_succ_cb.asConstSlice(u16);

        for (0..N) |blk| {
            const temp = temps[blk];
            var prop = DraftProposal{ .count = K, .from_pld = false };
            var prev_tok: u32 = anchors[blk];
            var cum_conf: f64 = 1.0;

            for (0..K) |slot_k| {
                const flat_i = blk * K + slot_k;
                var merged: [32]kernels_mod.TopKEntry = undefined;
                var n_m: usize = 0;
                const c0 = @min(local_topks[flat_i].count, DFLASH2_SELECTOR_TOP_K);
                for (0..c0) |i| {
                    merged[n_m] = local_topks[flat_i].entries[i];
                    n_m += 1;
                }
                if (tp == 2) {
                    const c1 = @min(peer_topk[flat_i].count, DFLASH2_SELECTOR_TOP_K);
                    for (0..c1) |i| {
                        merged[n_m] = peer_topk[flat_i].entries[i];
                        n_m += 1;
                    }
                }
                std.mem.sort(kernels_mod.TopKEntry, merged[0..n_m], {}, struct {
                    fn lt(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
                        if (a.logit != b.logit) return a.logit > b.logit;
                        return a.token_id < b.token_id;
                    }
                }.lt);
                const topk_n = @min(n_m, DFLASH2_SELECTOR_TOP_K);

                var q_vec: [DFLASH2_SELECTOR_RANK]f32 = undefined;
                const p_off = @as(usize, prev_tok) * DFLASH2_SELECTOR_RANK;
                const g_off = flat_i * DFLASH2_SELECTOR_RANK;
                for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                    q_vec[r_i] = weights_mod.bf16ToF32(pred_cb[p_off + r_i]) * weights_mod.bf16ToF32(g_all[g_off + r_i]);
                }

                var scores: [DFLASH2_SELECTOR_TOP_K]f64 = undefined;
                var best_idx: usize = 0;
                var best_score: f64 = -std.math.inf(f64);
                for (0..topk_n) |c| {
                    const cid = merged[c].token_id;
                    const s_off = @as(usize, cid) * DFLASH2_SELECTOR_RANK;
                    var dot_val: f32 = 0.0;
                    for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                        dot_val += q_vec[r_i] * weights_mod.bf16ToF32(succ_cb[s_off + r_i]);
                    }
                    const sc = @as(f64, merged[c].logit) + @as(f64, dot_val);
                    scores[c] = sc;
                    prop.q_dists[slot_k].ids[c] = cid;
                    if (sc > best_score) {
                        best_score = sc;
                        best_idx = c;
                    }
                }
                prop.q_dists[slot_k].count = topk_n;

                var slot_conf: f64 = 1.0;
                if (temp <= 0.0) {
                    const chosen = merged[best_idx].token_id;
                    prop.tokens[slot_k] = chosen;
                    for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] = if (c == best_idx) 1.0 else 0.0;
                    prev_tok = chosen;
                    if (self.adaptive_k) {
                        var sum_e: f64 = 0.0;
                        for (0..topk_n) |c| sum_e += @exp(scores[c] - best_score);
                        slot_conf = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
                    }
                } else {
                    const inv_t: f64 = 1.0 / @as(f64, temp);
                    var sum_p: f64 = 0.0;
                    for (0..topk_n) |c| {
                        const pr = @exp((scores[c] - best_score) * inv_t);
                        prop.q_dists[slot_k].probs[c] = pr;
                        sum_p += pr;
                    }
                    const inv_sum = 1.0 / sum_p;
                    for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] *= inv_sum;

                    const u = rngs[blk].nextF64();
                    var acc: f64 = 0.0;
                    var pick: usize = topk_n - 1;
                    for (0..topk_n) |c| {
                        acc += prop.q_dists[slot_k].probs[c];
                        if (u < acc) {
                            pick = c;
                            break;
                        }
                    }
                    prop.tokens[slot_k] = merged[pick].token_id;
                    prev_tok = merged[pick].token_id;
                    slot_conf = prop.q_dists[slot_k].probs[pick];
                }

                if (self.adaptive_k or self.batched_adaptive_k) {
                    cum_conf *= slot_conf;
                    const stop = if (self.batched_adaptive_k)
                        batchedAdaptiveKShouldStop(slot_k, slot_conf, cum_conf)
                    else
                        adaptiveKShouldStop(slot_k, slot_conf, cum_conf);
                    if (stop) {
                        prop.count = slot_k + 1;
                        break;
                    }
                }
            }
            out_props[blk] = prop;
        }
    }

    /// Runs the 5-layer TP=2 neural draft forward pass + head selection in SPMD lockstep!
    /// Returns filled `DraftProposal` on Rank 0 (empty on Rank 1).
    pub fn proposeNeuralLocked(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: anytype,
    ) !DraftProposal {
        return self.proposeNeuralForSlotLocked(0, ctx, ks, rdma, target_weights, anchor_tok, num_draft, temperature, rng);
    }

    pub fn proposeNeuralForSlotLocked(
        self: *Speculator,
        slot_id: u32,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: anytype,
    ) !DraftProposal {
        const dk = &(self.dk orelse return .{});
        const H: u32 = @intCast(constants.HIDDEN_SIZE);
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const K = @min(num_draft, MAX_DRAFT_TOKENS);
        if (K == 0) return .{};

        if (self.mode == .dflash2) {
            return self.proposeDFlash2Locked(slot_id, ctx, ks, dk, rdma, target_weights, anchor_tok, K, H, tp, v_local, temperature, rng);
        } else {
            return self.proposeDSparkLocked(ctx, ks, dk, rdma, target_weights, anchor_tok, K, H, tp, v_local, temperature, rng);
        }
    }

    /// P7-L6: Runs the exact same 5-layer DFlash2 backbone (0 extra GPU passes!) and builds a
    /// lossless 12-node 2-branch causal DraftTree on Rank 0 from top-16 logits + CandidateSelector.
    pub fn proposeDFlash2TreeForSlotLocked(
        self: *Speculator,
        slot_id: u32,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        enable_branches: bool,
        rng: anytype,
    ) !spec_tree.DraftTree {
        const dk = &(self.dk orelse return spec_tree.DraftTree.initRoot(anchor_tok));
        const H: u32 = @intCast(constants.HIDDEN_SIZE);
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const K = @min(num_draft, MAX_DRAFT_TOKENS);
        if (K == 0) return spec_tree.DraftTree.initRoot(anchor_tok);

        var peer_topk: [MAX_DRAFT_TOKENS]kernels_mod.LocalTopKOutput = undefined;
        try self.runDFlash2BackboneLocked(slot_id, ctx, ks, dk, rdma, target_weights, anchor_tok, K, H, tp, v_local, &peer_topk);
        if (self.rank != 0) return spec_tree.DraftTree.initRoot(anchor_tok);

        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        var merged_topks: [MAX_DRAFT_TOKENS]spec_tree.SlotCandidates = undefined;
        for (0..K) |slot| {
            merged_topks[slot] = spec_tree.mergeSlotTopK(&local_topks[slot], if (tp == 2) &peer_topk[slot] else null);
        }
        const max_nodes: usize = if (self.spec_tree_16 or self.spec_tree_adaptive) spec_tree.MAX_TREE_NODES else spec_tree.DEFAULT_TREE_NODES;
        const max_children: usize = if (self.spec_tree_16 or self.spec_tree_adaptive) spec_tree.MAX_CHILDREN else 2;
        if (self.spec_tree_adaptive) {
            return spec_tree.buildDFlash2TreeAdaptive(
                anchor_tok,
                K,
                merged_topks[0..K],
                self.sel_hidden_out.asConstSlice(u16),
                self.sel_pred_cb.asConstSlice(u16),
                self.sel_succ_cb.asConstSlice(u16),
                temperature,
                enable_branches,
                max_nodes,
                max_children,
                rng,
            );
        }
        return spec_tree.buildDFlash2TreeWithBudget(
            anchor_tok,
            K,
            merged_topks[0..K],
            self.sel_hidden_out.asConstSlice(u16),
            self.sel_pred_cb.asConstSlice(u16),
            self.sel_succ_cb.asConstSlice(u16),
            temperature,
            enable_branches,
            spec_tree.DEFAULT_BRANCH_PROB_THRESH,
            max_nodes,
            max_children,
            rng,
        );
    }

    fn runDFlash2BackboneLocked(
        self: *Speculator,
        slot_id: u32,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        dk: *const DraftKernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        K: usize,
        H: u32,
        tp: u32,
        v_local: u32,
        peer_topk: *[MAX_DRAFT_TOKENS]kernels_mod.LocalTopKOutput,
    ) !void {
        const s = self.effectiveSlot(slot_id);
        const cur_ctx_len: usize = if (s == 0 and self.ctx_len > 0) self.ctx_len else self.slot_ctx_len[s];
        const B: u32 = DFLASH2_BLOCK_SIZE; // 8: [anchor, MASK x 7]
        const q_local: u32 = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
        const hq_local: u32 = DFLASH2_Q_HEADS / tp; // 32
        const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4
        const inter_local: u32 = DFLASH2_INTERMEDIATE / tp; // 14336

        const tids = self.tok_ids.asSlice(u32);
        tids[0] = anchor_tok;
        for (1..DFLASH2_BLOCK_SIZE) |i| tids[i] = DFLASH2_MASK_TOKEN_ID;

        // 1. Raw target embeddings (NO embed_norm!) + Layer 0 input_layernorm
        const prof = self.profile;
        if (prof) self.prof_calls += 1;
        var pt: u64 = if (prof) draftNowNs() else 0;

        try ctx.cmdBegin();
        try ctx.encBegin();
        dk.dispatchEmbedRaw(ctx, self.tok_ids.gpu_addr, target_weights.embed_tokens.gpu_addr, self.h_buf.gpu_addr, B);
        ctx.barrier();

        const draft_ar_bytes = @as(usize, B) * constants.HIDDEN_SIZE * 2;
        const use_draft_pp = if (rdma) |r| (draft_ar_bytes <= r.streamMaxBytes()) else false;
        if (use_draft_pp) {
            try rdma.?.streamBeginDual(draft_ar_bytes, draft_ar_bytes);
        }

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.dflash2_layers[l];
            if (l == 0) {
                dk.dispatchRmsNormAdd(ctx, self.h_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, false);
                ctx.barrier();
            } else {
                const prev = &self.dflash2_layers[l - 1];
                dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, prev.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
                ctx.barrier();
            }

            self.dispatchDraftLinearW(ks, ctx, self.norm_buf.gpu_addr, &lw.attn_conv_proj, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.fused_weights) {
                self.dispatchDraftLinearW(ks, ctx, self.conv_out_buf.gpu_addr, &lw.qkv_proj, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
                ctx.barrier();
                dk.dispatchSplitQkvQkRope(ctx, self.qkv_tmp.gpu_addr, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, .{
                    .B = B,
                    .HQ = hq_local,
                    .HK = hk_local,
                    .D = DFLASH2_HEAD_DIM,
                    .pos_offset = @intCast(cur_ctx_len),
                    .mode = 1,
                });
                ctx.barrier();
            } else {
                const qkv_fp16 = self.prepareSharedFp16(ks, ctx, self.conv_out_buf.gpu_addr, B, H);
                self.dispatchDraftLinearSharedX(ks, ctx, self.conv_out_buf.gpu_addr, qkv_fp16, &lw.q_proj, self.q_buf.gpu_addr, B, q_local, H);
                self.dispatchDraftLinearSharedX(ks, ctx, self.conv_out_buf.gpu_addr, qkv_fp16, &lw.k_proj, self.k_buf.gpu_addr, B, kv_local, H);
                self.dispatchDraftLinearSharedX(ks, ctx, self.conv_out_buf.gpu_addr, qkv_fp16, &lw.v_proj, self.v_buf.gpu_addr, B, kv_local, H);
                ctx.barrier();

                dk.dispatchQwen3QkRope(ctx, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, self.dummy_zero.gpu_addr, self.dummy_zero.gpu_addr, .{
                    .B = B,
                    .HQ = hq_local,
                    .HK = hk_local,
                    .D = DFLASH2_HEAD_DIM,
                    .pos_offset = @intCast(cur_ctx_len),
                    .mode = 1,
                });
                ctx.barrier();
            }

            if (cur_ctx_len >= 128 and !self.attn_part_o.isEmpty()) {
                dk.dispatchQwen3AttnNax(ctx, self.q_buf.gpu_addr, self.dflash2KCacheAddr(l, slot_id), self.dflash2VCacheAddr(l, slot_id), self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_part_o.gpu_addr, self.attn_part_ml.gpu_addr, self.attn_out.gpu_addr, .{
                    .B = B,
                    .HQ = hq_local,
                    .HK = hk_local,
                    .D = DFLASH2_HEAD_DIM,
                    .ctx_len = @intCast(cur_ctx_len),
                    .num_splits = 16,
                    .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
                });
            } else {
                dk.dispatchQwen3Attn(ctx, self.q_buf.gpu_addr, self.dflash2KCacheAddr(l, slot_id), self.dflash2VCacheAddr(l, slot_id), self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_out.gpu_addr, .{
                    .B = B,
                    .HQ = hq_local,
                    .HK = hk_local,
                    .D = DFLASH2_HEAD_DIM,
                    .ctx_len = @intCast(cur_ctx_len),
                    .is_causal = 0,
                    .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
                });
            }
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.attn_out.gpu_addr, &lw.o_proj, self.branch_buf.gpu_addr, B, H, q_local);
            if (rdma) |r| {
                ctx.encEnd();
                try ctx.submitAndWaitFast();
                if (prof) {
                    const n1 = draftNowNs();
                    self.prof_attn_cb_ns += n1 - pt;
                    pt = n1;
                }
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_draft_pp) {
                    try r.streamAllReduceSumBf16(0, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
                if (prof) {
                    const n2 = draftNowNs();
                    self.prof_attn_rdma_ns += n2 - pt;
                    pt = n2;
                }
                try ctx.cmdBegin();
                try ctx.encBegin();
            } else {
                ctx.barrier();
            }
            dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.post_attn_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
            ctx.barrier();

            self.dispatchDraftLinearW(ks, ctx, self.norm_buf.gpu_addr, &lw.mlp_conv_proj, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.mlp_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.fused_weights) {
                self.dispatchDraftLinearW(ks, ctx, self.conv_out_buf.gpu_addr, &lw.gate_up_proj, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
                ctx.barrier();
                dk.dispatchSwigluFused(ctx, self.gate_up_tmp.gpu_addr, self.mlp_mid.gpu_addr, B, inter_local);
                ctx.barrier();
            } else {
                const mlp_fp16 = self.prepareSharedFp16(ks, ctx, self.conv_out_buf.gpu_addr, B, H);
                self.dispatchDraftLinearSharedX(ks, ctx, self.conv_out_buf.gpu_addr, mlp_fp16, &lw.gate_proj, self.mlp_gate.gpu_addr, B, inter_local, H);
                self.dispatchDraftLinearSharedX(ks, ctx, self.conv_out_buf.gpu_addr, mlp_fp16, &lw.up_proj, self.mlp_up.gpu_addr, B, inter_local, H);
                ctx.barrier();
                dk.dispatchSwiglu(ctx, self.mlp_gate.gpu_addr, self.mlp_up.gpu_addr, self.mlp_mid.gpu_addr, B * inter_local);
                ctx.barrier();
            }
            self.dispatchDraftLinearW(ks, ctx, self.mlp_mid.gpu_addr, &lw.down_proj, self.branch_buf.gpu_addr, B, H, inter_local);
            if (rdma) |r| {
                ctx.encEnd();
                try ctx.submitAndWaitFast();
                if (prof) {
                    const n1 = draftNowNs();
                    self.prof_mlp_cb_ns += n1 - pt;
                    pt = n1;
                }
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_draft_pp) {
                    try r.streamAllReduceSumBf16(1, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
                if (prof) {
                    const n2 = draftNowNs();
                    self.prof_mlp_rdma_ns += n2 - pt;
                    pt = n2;
                }
                try ctx.cmdBegin();
                try ctx.encBegin();
            } else {
                ctx.barrier();
            }
        }

        const last = &self.dflash2_layers[DRAFT_NUM_LAYERS - 1];
        dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, last.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, self.final_norm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
        ctx.barrier();

        const pred_h_addr = self.norm_buf.gpu_addr + @as(u64, constants.HIDDEN_SIZE * 2);
        const lm_p = kernels_mod.LmHeadParams{
            .M = @intCast(K),
            .V_local = v_local,
            .K = H,
            .group_size = 0,
            .output_multiplier = constants.OUTPUT_MULTIPLIER,
            .softcap = constants.FINAL_LOGIT_SOFTCAP,
        };
        self.dispatchDraftLmHead(ks, ctx, target_weights, pred_h_addr, self.base_logits.gpu_addr, lm_p);
        if (self.rank == 0) {
            self.dispatchDraftLinear(ks, ctx, pred_h_addr, self.sel_hidden_proj.gpu_addr, self.sel_hidden_out.gpu_addr, @intCast(K), @intCast(DFLASH2_SELECTOR_RANK), H);
        }
        ctx.barrier();

        ks.dispatchTopKReduceLocal(ctx, self.base_logits.gpu_addr, self.topk_local.gpu_addr, .{
            .M = @intCast(K),
            .V_local = v_local,
            .vocab_offset = self.rank * v_local,
            .k_out = @as(u32, @intCast(DFLASH2_SELECTOR_TOP_K)) | 0x80000000,
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();
        if (prof) {
            const n1 = draftNowNs();
            self.prof_head_cb_ns += n1 - pt;
            pt = n1;
        }

        if (rdma) |r| {
            try r.exchange(self.topk_local.host_ptr, @ptrCast(peer_topk), K * @sizeOf(kernels_mod.LocalTopKOutput));
        }
        if (prof) {
            self.prof_topk_rdma_ns += draftNowNs() - pt;
        }
    }

    pub fn printProfile(self: *const Speculator) void {
        if (!self.profile or self.prof_calls == 0) return;
        const d: f64 = @floatFromInt(self.prof_calls);
        const ac = @as(f64, @floatFromInt(self.prof_attn_cb_ns)) / 1e6 / d;
        const ar = @as(f64, @floatFromInt(self.prof_attn_rdma_ns)) / 1e6 / d;
        const mc = @as(f64, @floatFromInt(self.prof_mlp_cb_ns)) / 1e6 / d;
        const mr = @as(f64, @floatFromInt(self.prof_mlp_rdma_ns)) / 1e6 / d;
        const hc = @as(f64, @floatFromInt(self.prof_head_cb_ns)) / 1e6 / d;
        const tr = @as(f64, @floatFromInt(self.prof_topk_rdma_ns)) / 1e6 / d;
        std.debug.print(
            "[profile-draft] rank={d} ({d} calls): tot={d:.2}ms | 5L_attn_cb={d:.2}ms | 5L_attn_rdma={d:.2}ms | 5L_mlp_cb={d:.2}ms | 5L_mlp_rdma={d:.2}ms | head_cb={d:.2}ms | topk_rdma={d:.2}ms\n",
            .{ self.rank, self.prof_calls, ac + ar + mc + mr + hc + tr, ac, ar, mc, mr, hc, tr },
        );
    }

    fn proposeDFlash2Locked(
        self: *Speculator,
        slot_id: u32,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        dk: *const DraftKernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        K: usize,
        H: u32,
        tp: u32,
        v_local: u32,
        temperature: f32,
        rng: anytype,
    ) !DraftProposal {
        var peer_topk: [MAX_DRAFT_TOKENS]kernels_mod.LocalTopKOutput = undefined;
        try self.runDFlash2BackboneLocked(slot_id, ctx, ks, dk, rdma, target_weights, anchor_tok, K, H, tp, v_local, &peer_topk);
        if (self.rank != 0) return .{};

        // Rank 0 CandidateSelector sequential walk over K slots x 16 candidates (< 0.02 ms on CPU!)
        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        const g_all = self.sel_hidden_out.asConstSlice(u16);
        const pred_cb = self.sel_pred_cb.asConstSlice(u16);
        const succ_cb = self.sel_succ_cb.asConstSlice(u16);

        var prop = DraftProposal{ .count = K, .from_pld = false };
        var prev_tok: u32 = anchor_tok;
        var cum_conf: f64 = 1.0;

        for (0..K) |slot| {
            // Merge local top-16 + peer top-16 -> global top-16
            var merged: [32]kernels_mod.TopKEntry = undefined;
            var n: usize = 0;
            const c0 = @min(local_topks[slot].count, DFLASH2_SELECTOR_TOP_K);
            for (0..c0) |i| {
                merged[n] = local_topks[slot].entries[i];
                n += 1;
            }
            if (tp == 2) {
                const c1 = @min(peer_topk[slot].count, DFLASH2_SELECTOR_TOP_K);
                for (0..c1) |i| {
                    merged[n] = peer_topk[slot].entries[i];
                    n += 1;
                }
            }
            std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
                fn lt(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
                    if (a.logit != b.logit) return a.logit > b.logit;
                    return a.token_id < b.token_id;
                }
            }.lt);
            const topk_n = @min(n, DFLASH2_SELECTOR_TOP_K);

            // Precompute query vector: q_vec[r] = pred_cb[prev_tok, r] * g[slot, r]
            var q_vec: [DFLASH2_SELECTOR_RANK]f32 = undefined;
            const p_off = @as(usize, prev_tok) * DFLASH2_SELECTOR_RANK;
            const g_off = slot * DFLASH2_SELECTOR_RANK;
            for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                q_vec[r_i] = weights_mod.bf16ToF32(pred_cb[p_off + r_i]) * weights_mod.bf16ToF32(g_all[g_off + r_i]);
            }

            var scores: [DFLASH2_SELECTOR_TOP_K]f64 = undefined;
            var best_idx: usize = 0;
            var best_score: f64 = -std.math.inf(f64);
            for (0..topk_n) |c| {
                const cid = merged[c].token_id;
                const s_off = @as(usize, cid) * DFLASH2_SELECTOR_RANK;
                var dot_val: f32 = 0.0;
                for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                    dot_val += q_vec[r_i] * weights_mod.bf16ToF32(succ_cb[s_off + r_i]);
                }
                const sc = @as(f64, merged[c].logit) + @as(f64, dot_val);
                scores[c] = sc;
                prop.q_dists[slot].ids[c] = cid;
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = c;
                }
            }
            prop.q_dists[slot].count = topk_n;

            var slot_conf: f64 = 1.0;
            if (temperature <= 0.0) {
                const chosen = merged[best_idx].token_id;
                prop.tokens[slot] = chosen;
                for (0..topk_n) |c| prop.q_dists[slot].probs[c] = if (c == best_idx) 1.0 else 0.0;
                prev_tok = chosen;
                if (self.adaptive_k) {
                    var sum_e: f64 = 0.0;
                    for (0..topk_n) |c| sum_e += @exp(scores[c] - best_score);
                    slot_conf = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
                }
            } else {
                const inv_t: f64 = 1.0 / @as(f64, temperature);
                var sum_p: f64 = 0.0;
                for (0..topk_n) |c| {
                    const pr = @exp((scores[c] - best_score) * inv_t);
                    prop.q_dists[slot].probs[c] = pr;
                    sum_p += pr;
                }
                const inv_sum = 1.0 / sum_p;
                for (0..topk_n) |c| prop.q_dists[slot].probs[c] *= inv_sum;

                const u = rng.nextF64();
                var acc: f64 = 0.0;
                var pick: usize = topk_n - 1;
                for (0..topk_n) |c| {
                    acc += prop.q_dists[slot].probs[c];
                    if (u < acc) {
                        pick = c;
                        break;
                    }
                }
                prop.tokens[slot] = merged[pick].token_id;
                prev_tok = merged[pick].token_id;
                slot_conf = prop.q_dists[slot].probs[pick];
            }

            if (self.adaptive_k) {
                cum_conf *= slot_conf;
                if (adaptiveKShouldStop(slot, slot_conf, cum_conf)) {
                    prop.count = slot + 1;
                    break;
                }
            }
        }
        return prop;
    }

    fn proposeDSparkLocked(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *const kernels_mod.KernelSet,
        dk: *const DraftKernelSet,
        rdma: ?*rdma_mod.Rdma,
        target_weights: *const weights_mod.ModelWeights,
        anchor_tok: u32,
        K: usize,
        H: u32,
        tp: u32,
        v_local: u32,
        temperature: f32,
        rng: anytype,
    ) !DraftProposal {
        const B: u32 = DSPARK_BLOCK_SIZE; // 7: [anchor, MASK x 6] -> sample_from_anchor=true -> slots 0..6
        const q_local: u32 = (DSPARK_Q_HEADS / tp) * DSPARK_HEAD_DIM; // 4096
        const kv_local: u32 = (DSPARK_KV_HEADS / tp) * DSPARK_HEAD_DIM; // 512
        const hq_local: u32 = DSPARK_Q_HEADS / tp; // 64
        const hk_local: u32 = DSPARK_KV_HEADS / tp; // 8
        const inter_local: u32 = DSPARK_INTERMEDIATE / tp; // 8192
        const dummy = self.dummy_zero.gpu_addr;

        const tids = self.tok_ids.asSlice(u32);
        tids[0] = anchor_tok;
        for (1..DSPARK_BLOCK_SIZE) |i| tids[i] = DSPARK_MASK_TOKEN_ID;

        var h_cur = self.stream_a;
        var h_alt = self.stream_b;

        try ctx.cmdBegin();
        try ctx.encBegin();
        // Official DSpark uses raw target embed_tokens (no embed_norm) -> FP32 stream + Layer 0 pre_qkv_proj_norm!
        dk.dispatchEmbedRawF32PreNorm(
            ctx,
            self.tok_ids.gpu_addr,
            target_weights.embed_tokens.gpu_addr,
            self.dspark_layers[0].pre_qkv_norm.gpu_addr,
            h_cur.gpu_addr,
            self.norm_buf.gpu_addr,
            B,
        );
        ctx.barrier();

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.dspark_layers[l];
            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.q_proj.gpu_addr, self.q_buf.gpu_addr, B, q_local, H);
            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.k_proj.gpu_addr, self.k_buf.gpu_addr, B, kv_local, H);
            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.v_proj.gpu_addr, self.v_buf.gpu_addr, B, kv_local, H);
            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.o_gate_proj.gpu_addr, self.ogate_buf.gpu_addr, B, q_local, H);
            ctx.barrier();

            dk.dispatchDSparkQkRope(ctx, self.q_buf.gpu_addr, self.k_buf.gpu_addr, dummy, dummy, dummy, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .D = DSPARK_HEAD_DIM,
                .pos_offset = @intCast(self.ctx_len),
                .mode = 1,
                .query_scale = constants.QK_SCALE_FACTOR,
            });
            ctx.barrier();

            dk.dispatchDSparkAttnGate(ctx, self.q_buf.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.ogate_buf.gpu_addr, self.attn_out.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .D = DSPARK_HEAD_DIM,
                .ctx_len = @intCast(self.ctx_len),
                .is_causal = 1,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DSPARK_HEAD_DIM))),
            });
            ctx.barrier();

            ks.dispatchGemvBf16(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
            }

            // Attn residual + pre_ffn_norm -> Dense SwiGLU FFN -> down_proj
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchNormAddNorm(ctx, self.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, dummy, lw.pre_ffn_norm.gpu_addr, h_alt.gpu_addr, self.norm_buf.gpu_addr, .{
                .B = B,
                .D = H,
                .flags = 2,
            });
            std.mem.swap(GpuSlice, &h_cur, &h_alt);
            ctx.barrier();

            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.gate_proj.gpu_addr, self.mlp_gate.gpu_addr, B, inter_local, H);
            ks.dispatchGemvBf16(ctx, self.norm_buf.gpu_addr, lw.up_proj.gpu_addr, self.mlp_up.gpu_addr, B, inter_local, H);
            ctx.barrier();
            dk.dispatchSwiglu(ctx, self.mlp_gate.gpu_addr, self.mlp_up.gpu_addr, self.mlp_mid.gpu_addr, B * inter_local);
            ctx.barrier();
            ks.dispatchGemvBf16(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
            }

            try ctx.cmdBegin();
            try ctx.encBegin();
            const has_next = (l + 1 < DRAFT_NUM_LAYERS);
            const next_norm = if (has_next) self.dspark_layers[l + 1].pre_qkv_norm.gpu_addr else dummy;
            ks.dispatchNormAddNorm(ctx, self.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_ffn_norm.gpu_addr, next_norm, h_alt.gpu_addr, self.norm_buf.gpu_addr, .{
                .B = B,
                .D = H,
                .flags = 1 | (if (has_next) @as(u32, 2) else @as(u32, 0)),
            });
            std.mem.swap(GpuSlice, &h_cur, &h_alt);
            ctx.barrier();
        }

        // Final norm + target sharded lm_head RAW (both output_multiplier and softcap applied AFTER Markov bias!)
        ks.dispatchRmsNormF32ToBf16(ctx, h_cur.gpu_addr, self.final_norm.gpu_addr, self.norm_buf.gpu_addr, @intCast(K), H, constants.RMS_NORM_EPS);
        ctx.barrier();
        const lm_p = kernels_mod.LmHeadParams{
            .M = @intCast(K),
            .V_local = v_local,
            .K = H,
            .group_size = 0,
            .output_multiplier = 1.0, // Applied in draft_markov_bias_add after (base_logits + markov_bias)!
            .softcap = 0.0,
        };
        switch (target_weights.lm_head.format) {
            .bf16 => ks.dispatchLmHeadBf16(ctx, self.norm_buf.gpu_addr, target_weights.lm_head.data.gpu_addr, self.base_logits.gpu_addr, lm_p),
            .fp8 => ks.dispatchLmHeadFp8(ctx, self.norm_buf.gpu_addr, target_weights.lm_head.data.gpu_addr, target_weights.lm_head.scale.gpu_addr, self.base_logits.gpu_addr, lm_p),
            .nvfp4 => ks.dispatchLmHeadNvfp4(ctx, self.norm_buf.gpu_addr, target_weights.lm_head.data.gpu_addr, target_weights.lm_head.scale.gpu_addr, target_weights.lm_head.scale2.gpu_addr, self.base_logits.gpu_addr, lm_p),
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Sequential K-step VanillaMarkov head (0.11 ms/step!)
        var prop = DraftProposal{ .count = K, .from_pld = false };
        var prev_tok: u32 = anchor_tok;
        const w1_rows = self.markov_w1.asConstSlice(u16);
        const m_vec_dst = self.markov_vec.asSlice(u16);
        var peer_topk: kernels_mod.LocalTopKOutput = undefined;

        for (0..K) |slot| {
            // Copy prev_tok's 512-dim BF16 Markov embedding
            const r_off = @as(usize, prev_tok) * DSPARK_MARKOV_RANK;
            @memcpy(m_vec_dst[0..DSPARK_MARKOV_RANK], w1_rows[r_off .. r_off + DSPARK_MARKOV_RANK]);

            try ctx.cmdBegin();
            try ctx.encBegin();
            const slot_base_addr = self.base_logits.gpu_addr + @as(u64, slot * @as(usize, v_local) * 4);
            dk.dispatchMarkovBiasAdd(ctx, slot_base_addr, self.markov_vec.gpu_addr, self.markov_w2_local.gpu_addr, self.step_logits.gpu_addr, .{
                .V_local = v_local,
                .rank = DSPARK_MARKOV_RANK,
                .output_multiplier = constants.OUTPUT_MULTIPLIER,
                .softcap = constants.FINAL_LOGIT_SOFTCAP,
            });
            ctx.barrier();
            ks.dispatchTopKReduceLocal(ctx, self.step_logits.gpu_addr, self.topk_local.gpu_addr, .{
                .M = 1,
                .V_local = v_local,
                .vocab_offset = self.rank * v_local,
                .k_out = @as(u32, @intCast(DFLASH2_SELECTOR_TOP_K)) | 0x80000000,
            });
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            if (rdma) |r| {
                try r.exchange(self.topk_local.host_ptr, @ptrCast(&peer_topk), @sizeOf(kernels_mod.LocalTopKOutput));
            }
            const local_tk = &self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
            const peer_tk = if (tp == 2) &peer_topk else local_tk;

            var chosen: u32 = 0;
            if (self.rank == 0) {
                const dist = buildTargetDistribution(local_tk, peer_tk, temperature, 1.0, @intCast(DFLASH2_SELECTOR_TOP_K));
                const n_c = @min(dist.count, DFLASH2_SELECTOR_TOP_K);
                prop.q_dists[slot].count = n_c;
                for (0..n_c) |c| {
                    prop.q_dists[slot].ids[c] = dist.ids[c];
                    prop.q_dists[slot].probs[c] = dist.probs[c];
                }
                if (temperature <= 0.0) {
                    chosen = dist.ids[0];
                } else {
                    const u = rng.nextF64();
                    var acc: f64 = 0.0;
                    chosen = dist.ids[n_c - 1];
                    for (0..n_c) |c| {
                        acc += dist.probs[c];
                        if (u < acc) {
                            chosen = dist.ids[c];
                            break;
                        }
                    }
                }
                prop.tokens[slot] = chosen;
            }
            // Broadcast chosen token so Rank 1 stays in lockstep for next Markov step!
            if (rdma) |r| {
                if (slot + 1 < K) {
                    try r.ctrlBroadcast(&chosen, @sizeOf(u32));
                }
            }
            prev_tok = chosen;
        }
        return prop;
    }
};

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

fn applyNormGainInPlace(slice: []u16) void {
    for (slice) |*v| {
        v.* = weights_mod.normGainBf16(v.*);
    }
}

fn fillGateCoeffs(gate_bf16: []const u16, alpha_out: []f32, beta_out: []f32) void {
    for (gate_bf16, 0..) |g, i| {
        const c = weights_mod.residualGateCoefficients(g);
        alpha_out[i] = c.alpha;
        beta_out[i] = c.beta;
    }
}

// ============================================================================
// Unit Tests (PLD Matcher, Greedy Exactness, Leviathan/Chen Rejection Math, ABI)
// ============================================================================

const TestRng = struct {
    vals: []const f64,
    idx: usize = 0,
    pub fn nextF64(self: *TestRng) f64 {
        const v = self.vals[self.idx % self.vals.len];
        self.idx += 1;
        return v;
    }
};

test "speculative Metal param struct sizes match ABI" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(TapCopyParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DraftEmbedParams));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DraftConvParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DraftRmsAddParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(DraftQkRopeParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(DraftAttnParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DraftSwigluParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DraftMarkovParams));
}

test "PldMatcher exact 4-gram and 3-gram proposal" {
    var pld = try PldMatcher.init(std.testing.allocator);
    defer pld.deinit();

    const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30 };
    try pld.appendTokens(&prompt);

    var out: [7]u32 = undefined;
    const n = pld.propose(40, &out, 4);
    try std.testing.expectEqual(@as(usize, 7), n);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 50, 60, 70, 80, 90, 10, 20 }, out[0..n]);

    // Non-matching anchor returns 0
    try std.testing.expectEqual(@as(usize, 0), pld.propose(999, &out, 4));
}

test "verifyBlock greedy exactness and Leviathan/Chen stochastic rejection" {
    var prop = DraftProposal{ .count = 3, .from_pld = false };
    prop.tokens[0] = 10;
    prop.tokens[1] = 20;
    prop.tokens[2] = 30;

    var locals: [4]kernels_mod.LocalTopKOutput = @splat(.{
        .max_logit = 10.0,
        .sum_exp = 1.0,
        .count = 2,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    });
    // Slot 0 agrees on 10, slot 1 disagrees (target prefers 99), slot 2 agrees on 30, slot 3 bonus 77
    locals[0].entries[0] = .{ .logit = 10.0, .token_id = 10 };
    locals[0].entries[1] = .{ .logit = 5.0, .token_id = 11 };
    locals[1].entries[0] = .{ .logit = 10.0, .token_id = 99 };
    locals[1].entries[1] = .{ .logit = 5.0, .token_id = 20 };
    locals[2].entries[0] = .{ .logit = 10.0, .token_id = 30 };
    locals[3].entries[0] = .{ .logit = 10.0, .token_id = 77 };

    var rng = TestRng{ .vals = &[_]f64{ 0.5, 0.5, 0.5 } };
    const r_greedy = verifyBlock(&prop, &locals, &locals, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 1), r_greedy.accepted);
    try std.testing.expectEqual(@as(u32, 99), r_greedy.bonus_token);

    // Full accept when slot 1 matches 20
    locals[1].entries[0] = .{ .logit = 10.0, .token_id = 20 };
    const r_all = verifyBlock(&prop, &locals, &locals, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 3), r_all.accepted);
    try std.testing.expectEqual(@as(u32, 77), r_all.bonus_token);

    // Stochastic: q_0 gives prob 0.8 to tok 10, p_0 gives prob ~0.993 to tok 10 -> accept_prob = 1.0!
    // Slot 1: target prefers 99 (p(20) ~ 0.0067), q(20) = 0.9 -> accept_prob = 0.0074 < u=0.5 -> reject -> residual picks 99!
    locals[1].entries[0] = .{ .logit = 10.0, .token_id = 99 };
    locals[1].entries[1] = .{ .logit = 5.0, .token_id = 20 };
    prop.q_dists[0] = .{ .count = 2, .ids = .{ 10, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .probs = .{ 0.8, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } };
    prop.q_dists[1] = .{ .count = 2, .ids = .{ 20, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .probs = .{ 0.9, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } };
    var rng_s = TestRng{ .vals = &[_]f64{ 0.5, 0.5, 0.5 } };
    const r_stoch = verifyBlock(&prop, &locals, &locals, 1.0, 1.0, 0, &rng_s);
    try std.testing.expectEqual(@as(usize, 1), r_stoch.accepted);
    try std.testing.expectEqual(@as(u32, 99), r_stoch.bonus_token);
}

test "P6-L7 load-time FP8 DFlash2 linear parity and adaptive-K early-exit invariants" {
    // 1. DraftMode parsing
    try std.testing.expectEqual(DraftMode.bf16, try DraftMode.parse("bf16"));
    try std.testing.expectEqual(DraftMode.fp8, try DraftMode.parse("fp8"));
    try std.testing.expectError(error.InvalidDraftMode, DraftMode.parse("int4"));

    // 2. Adaptive-K early-exit predicate invariants
    // Never stops at slot 0 (always proposes at least 1 draft token!)
    try std.testing.expect(!adaptiveKShouldStop(0, 0.01, 0.01));
    // High confidence stays active through all slots
    try std.testing.expect(!adaptiveKShouldStop(1, 0.85, 0.72));
    try std.testing.expect(!adaptiveKShouldStop(5, 0.60, 0.20));
    // Drops out when per-slot confidence < 0.25 or cumulative confidence < 0.08
    try std.testing.expect(adaptiveKShouldStop(1, 0.20, 0.19));
    try std.testing.expect(adaptiveKShouldStop(3, 0.30, 0.07));

    // 3. Synthetic GPU parity: load-time quantizeBf16RowsToFp8 + HW gemm_fp8_nax_small vs BF16 GEMV at B=8!
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try kernels_mod.KernelSet.init(&ctx);
    defer ks.deinit();

    const M: u32 = 8; // exact DFlash2 block size
    const N: u32 = 256;
    const K: u32 = 512;
    const x_buf = try ctx.allocBuf(@as(usize, M) * K * 2);
    defer ctx.freeBuf(x_buf);
    const x_fp16 = try ctx.allocBuf(@as(usize, M) * K * 2);
    defer ctx.freeBuf(x_fp16);
    const w_bf16 = try ctx.allocBuf(@as(usize, N) * K * 2);
    defer ctx.freeBuf(w_bf16);
    const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
    defer ctx.freeBuf(w_fp8);
    const w_sc = try ctx.allocBuf(@as(usize, N) * 4);
    defer ctx.freeBuf(w_sc);
    const y_bf16 = try ctx.allocBuf(@as(usize, M) * N * 2);
    defer ctx.freeBuf(y_bf16);
    const y_fp8 = try ctx.allocBuf(@as(usize, M) * N * 2);
    defer ctx.freeBuf(y_fp8);
    try ctx.commitResidency();

    var state: u64 = 0x7766554433221100;
    for (x_buf.slice(u16), 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1;
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, @intCast((state >> 56) & 0x7F)));
    }
    for (w_bf16.slice(u16), 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1;
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, @intCast((state >> 56) & 0x7F)));
    }
    weights_mod.quantizeBf16RowsToFp8(w_bf16.slice(u16), w_fp8.contents()[0 .. @as(usize, N) * K], w_sc.slice(f32)[0..N], N, K);

    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_bf16.gpuAddr(), M, N, K);
    ks.dispatchGemmFp8NaxSmall(&ctx, x_buf.gpuAddr(), x_fp16.gpuAddr(), w_fp8.gpuAddr(), w_sc.gpuAddr(), y_fp8.gpuAddr(), M, N, K);
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    // Verify high cosine similarity (> 0.995) between BF16 and FP8 quantized draft projection!
    var dot_ab: f64 = 0.0;
    var norm_a: f64 = 0.0;
    var norm_b: f64 = 0.0;
    for (0..@as(usize, M) * N) |i| {
        const a: f64 = weights_mod.bf16ToF32(y_bf16.slice(u16)[i]);
        const b: f64 = weights_mod.bf16ToF32(y_fp8.slice(u16)[i]);
        dot_ab += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    const cos_sim = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
    try std.testing.expect(cos_sim > 0.995);
}

test "Adversarial P6-L7/L9: Speculator monotonic SWA watermark & partial draft_tail_start anti-corruption" {
    const alloc = std.testing.allocator;
    var sp = Speculator{
        .allocator = alloc,
        .mode = .dflash2,
        .enable_pld = false,
        .pld = try PldMatcher.init(alloc),
        .rank = 0,
        .world_size = 1,
    };
    defer sp.pld.deinit();

    // 1. Cold state refuses any prefix hit
    try std.testing.expect(!sp.isPrefixIntact(64, 128));

    // 2. Normal contiguous ingest [0..1000) accepts hit=960 for prompt=1024
    sp.recordIngestRange(0, 1000);
    try std.testing.expect(sp.has_ctx);
    try std.testing.expectEqual(@as(usize, 0), sp.valid_start);
    try std.testing.expectEqual(@as(usize, 1000), sp.ctx_len);
    try std.testing.expect(sp.isPrefixIntact(960, 1024));

    // 3. Bug 2C: Partial draft_tail_start ingest (prompt=2400 -> only [352..2400) ingested!)
    sp.resetKv();
    sp.recordIngestRange(352, 2048); // [352..2400)
    try std.testing.expectEqual(@as(usize, 352), sp.valid_start);
    try std.testing.expectEqual(@as(usize, 2400), sp.ctx_len);
    // Shorter follow-up prompt=2000, hit=1984 needs [0..1984), but [0..351] was NEVER ingested -> MUST REFUSE!
    try std.testing.expect(!sp.isPrefixIntact(1984, 2000));
    // Longer follow-up prompt=2500, hit=2368 needs min_needed = 2501 - 2048 = 453 >= 352 -> MUST ACCEPT!
    try std.testing.expect(sp.isPrefixIntact(2368, 2500));

    // 4. Bug 2B: Ring-wrap-then-shorter-branch (DRAFT_KV_CAPACITY = 2560, DRAFT_SWA_WINDOW = 2048)
    sp.resetKv();
    sp.recordIngestRange(0, 2600); // overwrote [0..39] -> valid_start = 40
    try std.testing.expectEqual(@as(usize, 40), sp.valid_start);
    // Rewind ctx_len to 2400 (simulating a valid hit at 2400), then ingest 10 tokens -> ctx_len = 2410
    sp.ctx_len = 2400;
    sp.recordIngestRange(2400, 10);
    try std.testing.expectEqual(@as(usize, 40), sp.valid_start); // Watermark preserved!
    try std.testing.expectEqual(@as(usize, 2410), sp.ctx_len);
    // Naive check (2410 - 1984 = 426 <= 512) would FALSELY accept prompt=2000, hit=1984,
    // but [0..39] was overwritten! Watermark catches it!
    try std.testing.expect(!sp.isPrefixIntact(1984, 2000));
    // Longer prompt=2450, hit=2368 needs min_needed = 403 >= 40 -> ACCEPT!
    try std.testing.expect(sp.isPrefixIntact(2368, 2450));

    // 5. resetKv clears everything
    sp.resetKv();
    try std.testing.expect(!sp.has_ctx);
    try std.testing.expectEqual(@as(usize, 0), sp.valid_start);
    try std.testing.expectEqual(@as(usize, 0), sp.ctx_len);
}

test "P6-L7 row-chunked Speculator.dispatchDraftLinearW FP8 NAX GPU parity (mc>=16, 4<=mc<16, mc<4 & guard canaries)" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try kernels_mod.KernelSet.init(&ctx);
    defer ks.deinit();

    const alloc = std.testing.allocator;
    const MAX_M: u32 = 151;
    const N: u32 = 137; // non-multiple of 64/16/4 to exercise interior + boundary tiles across all 4 FP8 kernels
    const K: u32 = 1280; // >1024 to exercise gemv_fp8_b1 smX main+tail & wide multi-tile NAX (mimics fc_w = 5*H)
    const row_bytes: usize = @as(usize, K) * 2;
    const MAX_CAP_ROWS: usize = 148;
    const GUARD_BYTES: usize = 4096;

    const x_buf = try ctx.allocBuf(@as(usize, MAX_M) * row_bytes);
    defer ctx.freeBuf(x_buf);
    const x_fp16 = try ctx.allocBuf(MAX_CAP_ROWS * row_bytes + GUARD_BYTES);
    defer ctx.freeBuf(x_fp16);
    const w_bf16 = try ctx.allocBuf(@as(usize, N) * row_bytes);
    defer ctx.freeBuf(w_bf16);
    const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
    defer ctx.freeBuf(w_fp8);
    const w_sc = try ctx.allocBuf(@as(usize, N) * 4);
    defer ctx.freeBuf(w_sc);
    const y_ref = try ctx.allocBuf(@as(usize, MAX_M) * N * 2);
    defer ctx.freeBuf(y_ref);
    const y_out = try ctx.allocBuf(@as(usize, MAX_M) * N * 2 + GUARD_BYTES);
    defer ctx.freeBuf(y_out);
    try ctx.commitResidency();

    // Populate distinct row-varying BF16 activations so any stale half_act_buf / missing barrier causes huge error.
    const f32ToBf16 = struct {
        fn conv(v: f32) u16 {
            const bits: u32 = @bitCast(v);
            return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
        }
    }.conv;

    var state: u64 = 0x13579BDF2468ACE0;
    const x_u16 = x_buf.slice(u16);
    for (0..MAX_M) |m| {
        const row_bias: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(m % 11)) - 5))) * 0.06;
        for (0..K) |k| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0; // [0, 1)
            x_u16[m * K + k] = f32ToBf16((u - 0.5) * 0.6 + row_bias);
        }
    }
    const w_u16 = w_bf16.slice(u16);
    for (0..@as(usize, N) * K) |i| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0;
        w_u16[i] = f32ToBf16((u - 0.5) * 0.4);
    }
    weights_mod.quantizeBf16RowsToFp8(w_u16, w_fp8.contents()[0 .. @as(usize, N) * K], w_sc.slice(f32)[0..N], N, K);

    const w_lin = DraftLinear{
        .data = .{ .host_ptr = w_fp8.contents(), .gpu_addr = w_fp8.gpuAddr(), .size = @as(usize, N) * K },
        .scale = .{ .host_ptr = w_sc.contents(), .gpu_addr = w_sc.gpuAddr(), .size = @as(usize, N) * 4 },
        .is_fp8 = true,
    };

    var sp = Speculator{
        .allocator = alloc,
        .mode = .dflash2,
        .enable_pld = false,
        .pld = try PldMatcher.init(alloc),
        .rank = 0,
        .world_size = 1,
        .draft_mode = .fp8,
    };
    defer sp.pld.deinit();

    const Case = struct {
        M: u32,
        cap_rows_raw: usize,
        cap_extra_bytes: usize,
    };
    const cases = [_]Case{
        // 1. Multi-chunk mc>=16 (20 -> 16) + 4<=mc<16 tail (9): chunks [16, 16, 9]
        .{ .M = 41, .cap_rows_raw = 20, .cap_extra_bytes = 128 },
        // 2. Multi-chunk mc>=16 (19 -> 16) + mc==3 tail (gemv_fp8_mb): chunks [16, 16, 3]
        .{ .M = 35, .cap_rows_raw = 19, .cap_extra_bytes = 0 },
        // 3. Multi-chunk mc>=16 (exact 16) + mc==1 tail (gemv_fp8_b1): chunks [16, 16, 1]
        .{ .M = 33, .cap_rows_raw = 16, .cap_extra_bytes = 0 },
        // 3b. Exact multiple of chunk_rows (zero tail): chunks [16, 16]
        .{ .M = 32, .cap_rows_raw = 16, .cap_extra_bytes = 0 },
        // 4. Multi-chunk 4<=max_rows_raw<16 (no 16-rounding: chunk_rows=7) + mc==2 tail: chunks [7, 7, 2]
        .{ .M = 16, .cap_rows_raw = 7, .cap_extra_bytes = 512 },
        // 5. fc_w-style multi-M-tile mc>128 (148 -> 144) + 4<=mc<16 tail (7): chunks [144, 7]
        .{ .M = 151, .cap_rows_raw = 148, .cap_extra_bytes = 0 },
        // 6. Single-shot NAX paths (M*K*2 <= half_act_buf.size): M>=16 and 4<=M<16
        .{ .M = 17, .cap_rows_raw = 20, .cap_extra_bytes = 0 },
        .{ .M = 8, .cap_rows_raw = 20, .cap_extra_bytes = 0 },
        // 7. Small-scratch fallback (half_act_buf.size < 4*row_bytes): gemv_fp8_mb (M=5) and gemv_fp8_b1 (M=1)
        .{ .M = 5, .cap_rows_raw = 3, .cap_extra_bytes = 0 },
        .{ .M = 1, .cap_rows_raw = 3, .cap_extra_bytes = 0 },
    };

    const CANARY_U8: u8 = 0xA5;
    const NAN_BF16: u16 = 0x7FC0;

    for (cases) |tc| {
        const cap_bytes = tc.cap_rows_raw * row_bytes + tc.cap_extra_bytes;
        try std.testing.expect(cap_bytes + GUARD_BYTES <= x_fp16.size());
        sp.half_act_buf = .{
            .host_ptr = x_fp16.contents(),
            .gpu_addr = x_fp16.gpuAddr(),
            .size = cap_bytes,
        };

        @memset(x_fp16.contents()[0..x_fp16.size()], CANARY_U8);
        @memset(y_ref.slice(u16), NAN_BF16);
        @memset(y_out.slice(u16), NAN_BF16);

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvFp8(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), w_sc.gpuAddr(), y_ref.gpuAddr(), tc.M, N, K, 0);
        ctx.barrier();
        sp.dispatchDraftLinearW(&ks, &ctx, x_buf.gpuAddr(), &w_lin, y_out.gpuAddr(), tc.M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const total_out = @as(usize, tc.M) * N;
        const ref_u16 = y_ref.slice(u16);
        const out_u16 = y_out.slice(u16);
        var max_ref_abs: f32 = 0.0;
        for (0..total_out) |i| {
            const r = weights_mod.bf16ToF32(ref_u16[i]);
            const v = weights_mod.bf16ToF32(out_u16[i]);
            try std.testing.expect(std.math.isFinite(r) and std.math.isFinite(v));
            if (@abs(r) > max_ref_abs) max_ref_abs = @abs(r);
            const tol = @max(@as(f32, 3e-2), @abs(r) * 0.02);
            if (@abs(r - v) > tol) {
                std.debug.print("dispatchDraftLinearW chunked FP8 mismatch M={d} cap_rows={d} row={d} col={d}: ref={d} got={d}\n", .{
                    tc.M, tc.cap_rows_raw, i / N, i % N, r, v,
                });
                return error.TestExpectedEqual;
            }
        }
        try std.testing.expect(max_ref_abs > 0.5);

        // Verify zero out-of-bounds writes past M*N in y_out
        for (out_u16[total_out..]) |sentinel| {
            try std.testing.expectEqual(NAN_BF16, sentinel);
        }
        // Verify zero buffer overrun past half_act_buf.size in x_fp16
        for (x_fp16.contents()[cap_bytes..x_fp16.size()]) |b| {
            try std.testing.expectEqual(CANARY_U8, b);
        }
    }

    // 8. Real fc_w inner dimension K = NUM_TAP_LAYERS * HIDDEN_SIZE (40960) row-chunked parity!
    {
        const FC_K: u32 = @intCast(NUM_TAP_LAYERS * constants.HIDDEN_SIZE); // 40960
        const FC_N: u32 = 64;
        const FC_MAX_M: u32 = 37; // exercises chunks [16, 16, 5] and [16, 16, 1] at exact fc_w width
        const fc_row_bytes: usize = @as(usize, FC_K) * 2;
        const fc_cap_rows: usize = 20; // rounds down to chunk_rows = 16
        const fc_cap_bytes: usize = fc_cap_rows * fc_row_bytes;

        const fc_x = try ctx.allocBuf(@as(usize, FC_MAX_M) * fc_row_bytes);
        defer ctx.freeBuf(fc_x);
        const fc_fp16 = try ctx.allocBuf(fc_cap_bytes + GUARD_BYTES);
        defer ctx.freeBuf(fc_fp16);
        const fc_w_fp8 = try ctx.allocBuf(@as(usize, FC_N) * FC_K);
        defer ctx.freeBuf(fc_w_fp8);
        const fc_w_sc = try ctx.allocBuf(@as(usize, FC_N) * 4);
        defer ctx.freeBuf(fc_w_sc);
        const fc_y_ref = try ctx.allocBuf(@as(usize, FC_MAX_M) * FC_N * 2);
        defer ctx.freeBuf(fc_y_ref);
        const fc_y_out = try ctx.allocBuf(@as(usize, FC_MAX_M) * FC_N * 2 + GUARD_BYTES);
        defer ctx.freeBuf(fc_y_out);
        try ctx.commitResidency();

        const fc_x_u16 = fc_x.slice(u16);
        for (0..FC_MAX_M) |m| {
            const sign_bit: u16 = if ((m & 1) == 0) 0 else 0x8000;
            const row_base_exp: u16 = 0x3BC0 + @as(u16, @intCast((m % 5) * 16)); // ~0.006..0.025
            for (0..FC_K) |k| {
                state = state *% 6364136223846793005 +% 1442695040888963407;
                const s: u16 = if (((state >> 63) & 1) == 0) sign_bit else (sign_bit ^ 0x8000);
                fc_x_u16[m * FC_K + k] = s | (row_base_exp + @as(u16, @intCast((state >> 56) & 0x3F)));
            }
        }
        for (fc_w_fp8.contents()[0 .. @as(usize, FC_N) * FC_K]) |*b| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const raw: u8 = @truncate(state >> 56);
            b.* = (raw & 0x80) | @as(u8, 0x20 + (raw & 0x27));
        }
        for (fc_w_sc.slice(f32)[0..FC_N], 0..) |*s, r| {
            s.* = 0.02 + @as(f32, @floatFromInt(r % 7)) * 0.005;
        }

        const fc_w_lin = DraftLinear{
            .data = .{ .host_ptr = fc_w_fp8.contents(), .gpu_addr = fc_w_fp8.gpuAddr(), .size = @as(usize, FC_N) * FC_K },
            .scale = .{ .host_ptr = fc_w_sc.contents(), .gpu_addr = fc_w_sc.gpuAddr(), .size = @as(usize, FC_N) * 4 },
            .is_fp8 = true,
        };
        sp.half_act_buf = .{
            .host_ptr = fc_fp16.contents(),
            .gpu_addr = fc_fp16.gpuAddr(),
            .size = fc_cap_bytes,
        };

        for ([_]u32{ 37, 33 }) |fc_m| {
            @memset(fc_fp16.contents()[0..fc_fp16.size()], CANARY_U8);
            @memset(fc_y_ref.slice(u16), NAN_BF16);
            @memset(fc_y_out.slice(u16), NAN_BF16);

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchGemvFp8(&ctx, fc_x.gpuAddr(), fc_w_fp8.gpuAddr(), fc_w_sc.gpuAddr(), fc_y_ref.gpuAddr(), fc_m, FC_N, FC_K, 0);
            ctx.barrier();
            sp.dispatchDraftLinearW(&ks, &ctx, fc_x.gpuAddr(), &fc_w_lin, fc_y_out.gpuAddr(), fc_m, FC_N, FC_K);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            const total = @as(usize, fc_m) * FC_N;
            const ref_s = fc_y_ref.slice(u16);
            const out_s = fc_y_out.slice(u16);
            var max_ref_abs: f32 = 0.0;
            for (0..total) |i| {
                const r = weights_mod.bf16ToF32(ref_s[i]);
                const v = weights_mod.bf16ToF32(out_s[i]);
                try std.testing.expect(std.math.isFinite(r) and std.math.isFinite(v));
                if (@abs(r) > max_ref_abs) max_ref_abs = @abs(r);
                const tol = @max(@as(f32, 4e-2), @abs(r) * 0.02);
                if (@abs(r - v) > tol) {
                    std.debug.print("dispatchDraftLinearW fc_w K=40960 mismatch M={d} row={d} col={d}: ref={d} got={d}\n", .{
                        fc_m, i / FC_N, i % FC_N, r, v,
                    });
                    return error.TestExpectedEqual;
                }
            }
            try std.testing.expect(max_ref_abs > 0.1);
            for (out_s[total..]) |sentinel| try std.testing.expectEqual(NAN_BF16, sentinel);
            for (fc_fp16.contents()[fc_cap_bytes..fc_fp16.size()]) |b| try std.testing.expectEqual(CANARY_U8, b);
        }
    }

    // 9. Unaligned-K chunking (`K = 100`, `K % 8 != 0`): chunk 1 starts at `m_off = 7` -> byte offset
    //    `7 * 100 * 2 = 1400` (`1400 % 16 == 8`), exercising `bf16_to_fp16_vec` scalar unaligned fallback,
    //    `gemm_fp8_nax_small`, `gemv_fp8_mb`, and `gemv_fp8_b1` against exact CPU FP64 ground truth!
    {
        const U_K: u32 = 100;
        const U_N: u32 = 71;
        const U_MAX_M: u32 = 17;
        const u_row_bytes: usize = @as(usize, U_K) * 2;
        const u_cap_rows: usize = 7; // chunk_rows = 7 -> [7, 7, 3] for M=17 and [7, 7, 1] for M=15
        const u_cap_bytes: usize = u_cap_rows * u_row_bytes;

        const u_x = try ctx.allocBuf(@as(usize, U_MAX_M) * u_row_bytes);
        defer ctx.freeBuf(u_x);
        const u_fp16 = try ctx.allocBuf(u_cap_bytes + GUARD_BYTES);
        defer ctx.freeBuf(u_fp16);
        const u_w_bf16 = try ctx.allocBuf(@as(usize, U_N) * u_row_bytes);
        defer ctx.freeBuf(u_w_bf16);
        const u_w_fp8 = try ctx.allocBuf(@as(usize, U_N) * U_K);
        defer ctx.freeBuf(u_w_fp8);
        const u_w_sc = try ctx.allocBuf(@as(usize, U_N) * 4);
        defer ctx.freeBuf(u_w_sc);
        const u_y_out = try ctx.allocBuf(@as(usize, U_MAX_M) * U_N * 2 + GUARD_BYTES);
        defer ctx.freeBuf(u_y_out);
        try ctx.commitResidency();

        const u_x_u16 = u_x.slice(u16);
        for (0..U_MAX_M) |m| {
            const row_bias: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(m % 9)) - 4))) * 0.08;
            for (0..U_K) |k| {
                state = state *% 6364136223846793005 +% 1442695040888963407;
                const u = @as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0;
                u_x_u16[m * U_K + k] = f32ToBf16((u - 0.5) * 0.7 + row_bias);
            }
        }
        const u_w_u16 = u_w_bf16.slice(u16);
        for (0..@as(usize, U_N) * U_K) |i| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0;
            u_w_u16[i] = f32ToBf16((u - 0.5) * 0.5);
        }
        const u_w_fp8_bytes = u_w_fp8.contents()[0 .. @as(usize, U_N) * U_K];
        const u_w_sc_f32 = u_w_sc.slice(f32)[0..U_N];
        weights_mod.quantizeBf16RowsToFp8(u_w_u16, u_w_fp8_bytes, u_w_sc_f32, U_N, U_K);

        const u_w_lin = DraftLinear{
            .data = .{ .host_ptr = u_w_fp8.contents(), .gpu_addr = u_w_fp8.gpuAddr(), .size = @as(usize, U_N) * U_K },
            .scale = .{ .host_ptr = u_w_sc.contents(), .gpu_addr = u_w_sc.gpuAddr(), .size = @as(usize, U_N) * 4 },
            .is_fp8 = true,
        };
        sp.half_act_buf = .{
            .host_ptr = u_fp16.contents(),
            .gpu_addr = u_fp16.gpuAddr(),
            .size = u_cap_bytes,
        };

        for ([_]u32{ 17, 15 }) |um| {
            @memset(u_fp16.contents()[0..u_fp16.size()], CANARY_U8);
            @memset(u_y_out.slice(u16), NAN_BF16);

            try ctx.cmdBegin();
            try ctx.encBegin();
            sp.dispatchDraftLinearW(&ks, &ctx, u_x.gpuAddr(), &u_w_lin, u_y_out.gpuAddr(), um, U_N, U_K);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            const out_s = u_y_out.slice(u16);
            var max_ref_abs: f32 = 0.0;
            for (0..um) |m| {
                for (0..U_N) |n| {
                    var acc: f64 = 0.0;
                    for (0..U_K) |k| {
                        const xv: f64 = weights_mod.bf16ToF32(u_x_u16[m * U_K + k]);
                        const wv: f64 = weights_mod.fp8E4M3ToF32(u_w_fp8_bytes[n * U_K + k]);
                        acc += xv * wv;
                    }
                    const r: f32 = @floatCast(acc * @as(f64, u_w_sc_f32[n]));
                    const v = weights_mod.bf16ToF32(out_s[m * U_N + n]);
                    try std.testing.expect(std.math.isFinite(r) and std.math.isFinite(v));
                    if (@abs(r) > max_ref_abs) max_ref_abs = @abs(r);
                    const tol = @max(@as(f32, 3e-2), @abs(r) * 0.02);
                    if (@abs(r - v) > tol) {
                        std.debug.print("dispatchDraftLinearW unaligned K=100 mismatch M={d} row={d} col={d}: ref={d} got={d}\n", .{
                            um, m, n, r, v,
                        });
                        return error.TestExpectedEqual;
                    }
                }
            }
            try std.testing.expect(max_ref_abs > 0.2);
            const total = @as(usize, um) * U_N;
            for (out_s[total..]) |sentinel| try std.testing.expectEqual(NAN_BF16, sentinel);
            for (u_fp16.contents()[u_cap_bytes..u_fp16.size()]) |b| try std.testing.expectEqual(CANARY_U8, b);
        }
    }

    // 10. BF16 wrapper path (`w.is_fp8 == false`) across M=17, 8, 3, 1 with `use_small_nax` false & true.
    {
        const w_bf16_lin = DraftLinear{
            .data = .{ .host_ptr = w_bf16.contents(), .gpu_addr = w_bf16.gpuAddr(), .size = @as(usize, N) * row_bytes },
            .is_fp8 = false,
        };
        for ([_]bool{ false, true }) |small_nax| {
            sp.use_small_nax = small_nax;
            for ([_]u32{ 17, 8, 3, 1 }) |bm| {
                @memset(y_ref.slice(u16), NAN_BF16);
                @memset(y_out.slice(u16), NAN_BF16);

                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_ref.gpuAddr(), bm, N, K);
                ctx.barrier();
                sp.dispatchDraftLinearW(&ks, &ctx, x_buf.gpuAddr(), &w_bf16_lin, y_out.gpuAddr(), bm, N, K);
                ctx.encEnd();
                try ctx.submitAndWaitFast();

                const total = @as(usize, bm) * N;
                const ref_s = y_ref.slice(u16);
                const out_s = y_out.slice(u16);
                for (0..total) |i| {
                    const r = weights_mod.bf16ToF32(ref_s[i]);
                    const v = weights_mod.bf16ToF32(out_s[i]);
                    try std.testing.expect(std.math.isFinite(r) and std.math.isFinite(v));
                    const tol = @max(@as(f32, 3e-2), @abs(r) * 0.02);
                    if (@abs(r - v) > tol) {
                        std.debug.print("dispatchDraftLinearW BF16 mismatch small_nax={} M={d} row={d} col={d}: ref={d} got={d}\n", .{
                            small_nax, bm, i / N, i % N, r, v,
                        });
                        return error.TestExpectedEqual;
                    }
                }
                for (out_s[total..]) |sentinel| try std.testing.expectEqual(NAN_BF16, sentinel);
            }
        }
    }
}

test "P7-L3 fused DFlash2 QKV, Gate+Up, and stacked 5-layer ctx KV row-band offsets & bit-identical FP8 quantization" {
    const H = constants.HIDDEN_SIZE;
    const tp: usize = 2;
    const q_local = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096
    const kv_local = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
    const inter_local = DFLASH2_INTERMEDIATE / tp; // 14336

    // 1. Exact GPU RAM budget equality between split and fused QKV & Gate+Up (both BF16 and FP8)
    for ([_]bool{ false, true }) |is_fp8| {
        var split_qkv = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserve(&split_qkv, q_local, H, is_fp8);
        DraftLinear.reserve(&split_qkv, kv_local, H, is_fp8);
        DraftLinear.reserve(&split_qkv, kv_local, H, is_fp8);

        var fused_qkv = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserve(&fused_qkv, q_local + 2 * kv_local, H, is_fp8);
        try std.testing.expectEqual(split_qkv.payload_bytes, fused_qkv.payload_bytes);
        try std.testing.expectEqual(split_qkv.totalSlabBytes(), fused_qkv.totalSlabBytes());

        var split_gu = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserve(&split_gu, inter_local, H, is_fp8);
        DraftLinear.reserve(&split_gu, inter_local, H, is_fp8);

        var fused_gu = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        DraftLinear.reserve(&fused_gu, 2 * inter_local, H, is_fp8);
        try std.testing.expectEqual(split_gu.payload_bytes, fused_gu.payload_bytes);
        try std.testing.expectEqual(split_gu.totalSlabBytes(), fused_gu.totalSlabBytes());
    }

    // 2. Verify stacked 5-layer ctx_kv_stacked FP8 footprint (~40 MiB/Mac for TP=2)
    var ctx_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
    DraftLinear.reserve(&ctx_plan, DRAFT_NUM_LAYERS * 2 * kv_local, H, true);
    try std.testing.expectEqual(@as(usize, 5120 * 8192 + 5120 * 4), ctx_plan.payload_bytes);

    // 3. Bit-exact row-band packing & FP8/BF16 parity between split and fused DraftLinear layouts
    const alloc = std.testing.allocator;
    const cols: usize = 64;
    const q_rows: usize = 16;
    const kv_rows: usize = 4;
    const inter_rows: usize = 12;
    const qkv_rows = q_rows + 2 * kv_rows;
    const gu_rows = 2 * inter_rows;
    const ctx_rows = DRAFT_NUM_LAYERS * 2 * kv_rows;

    var state: u64 = 0xDEADBEEF_87654321;
    const nextBf16 = struct {
        fn gen(s: *u64) u16 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) / 16777216.0;
            return weights_mod.f32ToBf16((u - 0.5) * 3.5);
        }
    }.gen;

    for ([_]bool{ false, true }) |is_fp8| {
        const elem_bytes: usize = if (is_fp8) 1 else 2;
        const ctx_data = try alloc.alloc(u8, ctx_rows * cols * elem_bytes);
        defer alloc.free(ctx_data);
        const ctx_scale = try alloc.alloc(f32, if (is_fp8) ctx_rows else 0);
        defer alloc.free(ctx_scale);

        for (0..DRAFT_NUM_LAYERS) |l| {
            const q_src = try alloc.alloc(u16, q_rows * cols);
            defer alloc.free(q_src);
            const k_src = try alloc.alloc(u16, kv_rows * cols);
            defer alloc.free(k_src);
            const v_src = try alloc.alloc(u16, kv_rows * cols);
            defer alloc.free(v_src);
            const g_src = try alloc.alloc(u16, inter_rows * cols);
            defer alloc.free(g_src);
            const u_src = try alloc.alloc(u16, inter_rows * cols);
            defer alloc.free(u_src);

            for (q_src) |*x| x.* = nextBf16(&state);
            for (k_src) |*x| x.* = nextBf16(&state);
            for (v_src) |*x| x.* = nextBf16(&state);
            for (g_src) |*x| x.* = nextBf16(&state);
            for (u_src) |*x| x.* = nextBf16(&state);

            // Split reference buffers
            const q_ref_d = try alloc.alloc(u8, q_rows * cols * elem_bytes);
            defer alloc.free(q_ref_d);
            const k_ref_d = try alloc.alloc(u8, kv_rows * cols * elem_bytes);
            defer alloc.free(k_ref_d);
            const v_ref_d = try alloc.alloc(u8, kv_rows * cols * elem_bytes);
            defer alloc.free(v_ref_d);
            const g_ref_d = try alloc.alloc(u8, inter_rows * cols * elem_bytes);
            defer alloc.free(g_ref_d);
            const u_ref_d = try alloc.alloc(u8, inter_rows * cols * elem_bytes);
            defer alloc.free(u_ref_d);

            const q_ref_s = try alloc.alloc(f32, if (is_fp8) q_rows else 0);
            defer alloc.free(q_ref_s);
            const k_ref_s = try alloc.alloc(f32, if (is_fp8) kv_rows else 0);
            defer alloc.free(k_ref_s);
            const v_ref_s = try alloc.alloc(f32, if (is_fp8) kv_rows else 0);
            defer alloc.free(v_ref_s);
            const g_ref_s = try alloc.alloc(f32, if (is_fp8) inter_rows else 0);
            defer alloc.free(g_ref_s);
            const u_ref_s = try alloc.alloc(f32, if (is_fp8) inter_rows else 0);
            defer alloc.free(u_ref_s);

            if (is_fp8) {
                weights_mod.quantizeBf16RowsToFp8(q_src, q_ref_d, q_ref_s, q_rows, cols);
                weights_mod.quantizeBf16RowsToFp8(k_src, k_ref_d, k_ref_s, kv_rows, cols);
                weights_mod.quantizeBf16RowsToFp8(v_src, v_ref_d, v_ref_s, kv_rows, cols);
                weights_mod.quantizeBf16RowsToFp8(g_src, g_ref_d, g_ref_s, inter_rows, cols);
                weights_mod.quantizeBf16RowsToFp8(u_src, u_ref_d, u_ref_s, inter_rows, cols);
            } else {
                @memcpy(q_ref_d, std.mem.sliceAsBytes(q_src));
                @memcpy(k_ref_d, std.mem.sliceAsBytes(k_src));
                @memcpy(v_ref_d, std.mem.sliceAsBytes(v_src));
                @memcpy(g_ref_d, std.mem.sliceAsBytes(g_src));
                @memcpy(u_ref_d, std.mem.sliceAsBytes(u_src));
            }

            // Fused buffers packed via packFusedDraftLinearRows
            const qkv_d = try alloc.alloc(u8, qkv_rows * cols * elem_bytes);
            defer alloc.free(qkv_d);
            const qkv_s = try alloc.alloc(f32, if (is_fp8) qkv_rows else 0);
            defer alloc.free(qkv_s);

            packFusedDraftLinearRows(q_src, qkv_d, qkv_s, is_fp8, 0, q_rows, cols);
            packFusedDraftLinearRows(k_src, qkv_d, qkv_s, is_fp8, q_rows, kv_rows, cols);
            packFusedDraftLinearRows(v_src, qkv_d, qkv_s, is_fp8, q_rows + kv_rows, kv_rows, cols);

            // Copy [K_l; V_l] into stacked ctx_kv at layer offset l * 2 * kv_rows
            copyDraftLinearRows(qkv_d, qkv_s, ctx_data, ctx_scale, is_fp8, q_rows, l * 2 * kv_rows, 2 * kv_rows, cols);

            const gu_d = try alloc.alloc(u8, gu_rows * cols * elem_bytes);
            defer alloc.free(gu_d);
            const gu_s = try alloc.alloc(f32, if (is_fp8) gu_rows else 0);
            defer alloc.free(gu_s);

            packFusedDraftLinearRows(g_src, gu_d, gu_s, is_fp8, 0, inter_rows, cols);
            packFusedDraftLinearRows(u_src, gu_d, gu_s, is_fp8, inter_rows, inter_rows, cols);

            // Verify zero-copy DraftLinear.rowSlice views match split data & scales bit-for-bit!
            const qkv_lin = DraftLinear{
                .data = .{ .host_ptr = qkv_d.ptr, .gpu_addr = 0x10000, .size = qkv_d.len },
                .scale = if (is_fp8) .{ .host_ptr = @ptrCast(qkv_s.ptr), .gpu_addr = 0x20000, .size = qkv_s.len * 4 } else GpuSlice.empty,
                .is_fp8 = is_fp8,
            };
            const q_view = qkv_lin.rowSlice(0, q_rows, cols);
            const k_view = qkv_lin.rowSlice(q_rows, kv_rows, cols);
            const v_view = qkv_lin.rowSlice(q_rows + kv_rows, kv_rows, cols);

            try std.testing.expectEqualSlices(u8, q_ref_d, q_view.data.asConstBytes());
            try std.testing.expectEqualSlices(u8, k_ref_d, k_view.data.asConstBytes());
            try std.testing.expectEqualSlices(u8, v_ref_d, v_view.data.asConstBytes());

            const gu_lin = DraftLinear{
                .data = .{ .host_ptr = gu_d.ptr, .gpu_addr = 0x30000, .size = gu_d.len },
                .scale = if (is_fp8) .{ .host_ptr = @ptrCast(gu_s.ptr), .gpu_addr = 0x40000, .size = gu_s.len * 4 } else GpuSlice.empty,
                .is_fp8 = is_fp8,
            };
            const g_view = gu_lin.rowSlice(0, inter_rows, cols);
            const u_view = gu_lin.rowSlice(inter_rows, inter_rows, cols);
            try std.testing.expectEqualSlices(u8, g_ref_d, g_view.data.asConstBytes());
            try std.testing.expectEqualSlices(u8, u_ref_d, u_view.data.asConstBytes());

            // Verify stacked ctx_kv_stacked layer l matches split k_proj & v_proj bit-for-bit
            const ctx_lin = DraftLinear{
                .data = .{ .host_ptr = ctx_data.ptr, .gpu_addr = 0x50000, .size = ctx_data.len },
                .scale = if (is_fp8) .{ .host_ptr = @ptrCast(ctx_scale.ptr), .gpu_addr = 0x60000, .size = ctx_scale.len * 4 } else GpuSlice.empty,
                .is_fp8 = is_fp8,
            };
            const ctx_k_view = ctx_lin.rowSlice(l * 2 * kv_rows, kv_rows, cols);
            const ctx_v_view = ctx_lin.rowSlice(l * 2 * kv_rows + kv_rows, kv_rows, cols);
            try std.testing.expectEqualSlices(u8, k_ref_d, ctx_k_view.data.asConstBytes());
            try std.testing.expectEqualSlices(u8, v_ref_d, ctx_v_view.data.asConstBytes());

            if (is_fp8) {
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(q_ref_s), q_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(k_ref_s), k_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(v_ref_s), v_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(g_ref_s), g_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(u_ref_s), u_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(k_ref_s), ctx_k_view.scale.asConstBytes());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(v_ref_s), ctx_v_view.scale.asConstBytes());
            }
        }
    }
}

test "Phase 7 DraftKernelSet GPU parity: split QKV+RoPE, fused SwiGLU, stacked ctx KV scatter, draft_kv_copy_page" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var dk = try DraftKernelSet.init(&ctx);
    defer dk.deinit();

    var st: u64 = 0xD1A5_7007_CAFE_BEEF;
    const nextBf16 = struct {
        fn gen(s: *u64) u16 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f32, @floatFromInt(@as(u32, @truncate(s.* >> 40)))) / 16777216.0;
            return weights_mod.f32ToBf16((u - 0.5) * 2.0);
        }
    }.gen;

    const B: u32 = 8;
    const HQ: u32 = 8;
    const HK: u32 = 4;
    const D: u32 = 128;
    const N_INTER: u32 = 256;
    const CAP: u32 = 256;

    const qkv_packed = try ctx.allocBuf(@as(usize, B) * (HQ + 2 * HK) * D * 2);
    defer ctx.freeBuf(qkv_packed);
    const q_ref = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(q_ref);
    const k_ref = try ctx.allocBuf(@as(usize, B) * HK * D * 2);
    defer ctx.freeBuf(k_ref);
    const q_fus = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(q_fus);
    const k_fus = try ctx.allocBuf(@as(usize, B) * HK * D * 2);
    defer ctx.freeBuf(k_fus);
    const v_fus = try ctx.allocBuf(@as(usize, B) * HK * D * 2);
    defer ctx.freeBuf(v_fus);
    const qnw = try ctx.allocBuf(@as(usize, D) * 2);
    defer ctx.freeBuf(qnw);
    const knw = try ctx.allocBuf(@as(usize, D) * 2);
    defer ctx.freeBuf(knw);
    const gu_packed = try ctx.allocBuf(@as(usize, B) * 2 * N_INTER * 2);
    defer ctx.freeBuf(gu_packed);
    const g_sep = try ctx.allocBuf(@as(usize, B) * N_INTER * 2);
    defer ctx.freeBuf(g_sep);
    const u_sep = try ctx.allocBuf(@as(usize, B) * N_INTER * 2);
    defer ctx.freeBuf(u_sep);
    const sw_ref = try ctx.allocBuf(@as(usize, B) * N_INTER * 2);
    defer ctx.freeBuf(sw_ref);
    const sw_fus = try ctx.allocBuf(@as(usize, B) * N_INTER * 2);
    defer ctx.freeBuf(sw_fus);
    const ring_k = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
    defer ctx.freeBuf(ring_k);
    const ring_v = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
    defer ctx.freeBuf(ring_v);
    const ring_k2 = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
    defer ctx.freeBuf(ring_k2);
    const ring_v2 = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
    defer ctx.freeBuf(ring_v2);
    const pool_k = try ctx.allocBuf(4 * @as(usize, HK) * 64 * D * 2);
    defer ctx.freeBuf(pool_k);
    const pool_v = try ctx.allocBuf(4 * @as(usize, HK) * 64 * D * 2);
    defer ctx.freeBuf(pool_v);
    const dummy = try ctx.allocBuf(256);
    defer ctx.freeBuf(dummy);
    try ctx.commitResidency();

    for (qnw.slice(u16)) |*v| v.* = nextBf16(&st);
    for (knw.slice(u16)) |*v| v.* = nextBf16(&st);
    for (qkv_packed.slice(u16)) |*v| v.* = nextBf16(&st);
    for (0..B) |b| {
        const rs = (HQ + 2 * HK) * D;
        @memcpy(q_ref.slice(u16)[b * HQ * D .. (b + 1) * HQ * D], qkv_packed.slice(u16)[b * rs .. b * rs + HQ * D]);
        @memcpy(k_ref.slice(u16)[b * HK * D .. (b + 1) * HK * D], qkv_packed.slice(u16)[b * rs + HQ * D .. b * rs + (HQ + HK) * D]);
    }
    for (gu_packed.slice(u16)) |*v| v.* = nextBf16(&st);
    for (0..B) |b| {
        @memcpy(g_sep.slice(u16)[b * N_INTER .. (b + 1) * N_INTER], gu_packed.slice(u16)[b * 2 * N_INTER .. b * 2 * N_INTER + N_INTER]);
        @memcpy(u_sep.slice(u16)[b * N_INTER .. (b + 1) * N_INTER], gu_packed.slice(u16)[b * 2 * N_INTER + N_INTER .. (b + 1) * 2 * N_INTER]);
    }
    for (ring_k.slice(u16)) |*v| v.* = nextBf16(&st);
    for (ring_v.slice(u16)) |*v| v.* = nextBf16(&st);
    @memset(ring_k2.slice(u16), 0);
    @memset(ring_v2.slice(u16), 0);

    try ctx.cmdBegin();
    try ctx.encBegin();
    dk.dispatchQwen3QkRope(&ctx, q_ref.gpuAddr(), k_ref.gpuAddr(), dummy.gpuAddr(), qnw.gpuAddr(), knw.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = B, .HQ = HQ, .HK = HK, .D = D, .pos_offset = 17, .mode = 1 });
    dk.dispatchSplitQkvQkRope(&ctx, qkv_packed.gpuAddr(), q_fus.gpuAddr(), k_fus.gpuAddr(), v_fus.gpuAddr(), qnw.gpuAddr(), knw.gpuAddr(), .{ .B = B, .HQ = HQ, .HK = HK, .D = D, .pos_offset = 17, .mode = 1 });
    dk.dispatchSwiglu(&ctx, g_sep.gpuAddr(), u_sep.gpuAddr(), sw_ref.gpuAddr(), B * N_INTER);
    dk.dispatchSwigluFused(&ctx, gu_packed.gpuAddr(), sw_fus.gpuAddr(), B, N_INTER);
    // Save 64-tok page at ring_pos=64 -> draft_page_id=2, then restore -> ring_k2/ring_v2
    dk.dispatchKvCopyPage(&ctx, ring_k.gpuAddr(), ring_v.gpuAddr(), pool_k.gpuAddr(), pool_v.gpuAddr(), .{ .HK = HK, .ring_cap = CAP, .ring_pos = 64, .draft_page_id = 2, .direction = 0 });
    ctx.barrier();
    dk.dispatchKvCopyPage(&ctx, ring_k2.gpuAddr(), ring_v2.gpuAddr(), pool_k.gpuAddr(), pool_v.gpuAddr(), .{ .HK = HK, .ring_cap = CAP, .ring_pos = 64, .draft_page_id = 2, .direction = 1 });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    // Bit-exact match for Q, K, V, SwiGLU, and round-trip KV page save/restore!
    try std.testing.expectEqualSlices(u16, q_ref.slice(u16), q_fus.slice(u16));
    try std.testing.expectEqualSlices(u16, k_ref.slice(u16), k_fus.slice(u16));
    try std.testing.expectEqualSlices(u16, sw_ref.slice(u16), sw_fus.slice(u16));
    for (0..HK) |kh| {
        const off = (kh * CAP + 64) * D;
        const len = 64 * D;
        try std.testing.expectEqualSlices(u16, ring_k.slice(u16)[off .. off + len], ring_k2.slice(u16)[off .. off + len]);
        try std.testing.expectEqualSlices(u16, ring_v.slice(u16)[off .. off + len], ring_v2.slice(u16)[off .. off + len]);
    }
}

test "P17-L2a GPU parity: NAX split-K DFlash2 attention (single B=8 & batched 4-slot B=32 with ring wrap)" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var dk = try DraftKernelSet.init(&ctx);
    defer dk.deinit();

    const HQ: u32 = 32;
    const HK: u32 = 4;
    const D: u32 = 128;
    const CAP: u32 = DRAFT_KV_CAPACITY;
    const SLOTS: u32 = 4;
    const B_bat: u32 = SLOTS * DFLASH2_BLOCK_SIZE; // 32

    const q_b = try ctx.allocBuf(@as(usize, B_bat) * HQ * D * 2);
    defer ctx.freeBuf(q_b);
    const kc_b = try ctx.allocBuf(@as(usize, SLOTS) * HK * CAP * D * 2);
    defer ctx.freeBuf(kc_b);
    const vc_b = try ctx.allocBuf(@as(usize, SLOTS) * HK * CAP * D * 2);
    defer ctx.freeBuf(vc_b);
    const kb_b = try ctx.allocBuf(@as(usize, B_bat) * HK * D * 2);
    defer ctx.freeBuf(kb_b);
    const vb_b = try ctx.allocBuf(@as(usize, B_bat) * HK * D * 2);
    defer ctx.freeBuf(vb_b);
    const o_ref = try ctx.allocBuf(@as(usize, B_bat) * HQ * D * 2);
    defer ctx.freeBuf(o_ref);
    const o_nax = try ctx.allocBuf(@as(usize, B_bat) * HQ * D * 2);
    defer ctx.freeBuf(o_nax);
    const part_o = try ctx.allocBuf(256 * @as(usize, HQ) * D * 4);
    defer ctx.freeBuf(part_o);
    const part_ml = try ctx.allocBuf(256 * @as(usize, HQ) * 8);
    defer ctx.freeBuf(part_ml);
    try ctx.commitResidency();

    const nextBf16 = struct {
        fn f(s: *u64) u16 {
            s.* = s.* *% 6364136223846793005 +% 1;
            const sign: u16 = if ((s.* & 1) != 0) 0x8000 else 0;
            return sign | 0x3C00 | @as(u16, @intCast((s.* >> 56) & 0x3F));
        }
    }.f;
    var st: u64 = 0x1700_BEEF_CAFE_5678;
    for (q_b.slice(u16)) |*v| v.* = nextBf16(&st);
    for (kc_b.slice(u16)) |*v| v.* = nextBf16(&st);
    for (vc_b.slice(u16)) |*v| v.* = nextBf16(&st);
    for (kb_b.slice(u16)) |*v| v.* = nextBf16(&st);
    for (vb_b.slice(u16)) |*v| v.* = nextBf16(&st);

    const scale = 1.0 / @sqrt(@as(f32, 128.0));

    // 1. Single-slot B=8 with ring-wrapped ctx_len=2500 (tests window masking p_min_b > p_min0!)
    try ctx.cmdBegin();
    try ctx.encBegin();
    dk.dispatchQwen3Attn(&ctx, q_b.gpuAddr(), kc_b.gpuAddr(), vc_b.gpuAddr(), kb_b.gpuAddr(), vb_b.gpuAddr(), o_ref.gpuAddr(), .{
        .B = 8, .HQ = HQ, .HK = HK, .D = D, .ctx_len = 2500, .is_causal = 0, .attn_scale = scale,
    });
    dk.dispatchQwen3AttnNax(&ctx, q_b.gpuAddr(), kc_b.gpuAddr(), vc_b.gpuAddr(), kb_b.gpuAddr(), vb_b.gpuAddr(), part_o.gpuAddr(), part_ml.gpuAddr(), o_nax.gpuAddr(), .{
        .B = 8, .HQ = HQ, .HK = HK, .D = D, .ctx_len = 2500, .num_splits = 16, .attn_scale = scale,
    });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    for (o_ref.slice(u16)[0 .. 8 * HQ * D], o_nax.slice(u16)[0 .. 8 * HQ * D]) |a, b| {
        const fa = weights_mod.bf16ToF32(a);
        const fb = weights_mod.bf16ToF32(b);
        try std.testing.expect(@abs(fa - fb) <= 2e-3);
    }

    // 2. Batched 4-slot B=32 with mixed ctx_lens (short, exact-2048, wrapped, zero-ctx)
    const bp = DraftBatchedAttnParams{
        .num_blocks = 4, .HQ = HQ, .HK = HK, .attn_scale = scale,
        .slot_ids = .{ 3, 1, 0, 2 },
        .ctx_lens = .{ 512, 2048, 3000, 0 },
    };
    try ctx.cmdBegin();
    try ctx.encBegin();
    dk.dispatchQwen3AttnBatched(&ctx, q_b.gpuAddr(), kc_b.gpuAddr(), vc_b.gpuAddr(), kb_b.gpuAddr(), vb_b.gpuAddr(), o_ref.gpuAddr(), bp);
    dk.dispatchQwen3AttnBatchedNax(&ctx, q_b.gpuAddr(), kc_b.gpuAddr(), vc_b.gpuAddr(), kb_b.gpuAddr(), vb_b.gpuAddr(), part_o.gpuAddr(), part_ml.gpuAddr(), o_nax.gpuAddr(), bp, 8);
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    for (o_ref.slice(u16), o_nax.slice(u16)) |a, b| {
        const fa = weights_mod.bf16ToF32(a);
        const fb = weights_mod.bf16ToF32(b);
        try std.testing.expect(@abs(fa - fb) <= 2e-3);
    }
}
