//! Dual-Mac SPMD Tensor-Parallel (TP=2) Inference Engine for Muse-Spark-Open-816B-A42B-NVFP4.
//!
//! Architecture:
//! - Metal 4.1 (`MTL4CommandBuffer` + `MTL4ArgumentTable` + `MTLResidencySet`) on both M5 Ultras
//! - Native dual-rail Thunderbolt 5 RDMA (`rdma_en13` + `rdma_en4`) with zero-copy GPU staging
//! - Exact match to `mlx_vlm/models/muse_spark/{language,muse_spark,processing_muse_spark}.py`
//! - Zero post-init GPU allocations during prefill or decode
//! - All 4 input modalities: Text, Image, Video (with exact timestamps), and Audio (24 kHz mono)
//! - Clean hooks for Phase 4 levers: split decode expert projs (L2), NAX chunking (L4),
//!   hidden-state taps for speculative drafters (L5), quantized dense/KV modes (L7/L8),
//!   and ring-safe unified-RAM prefix KV caching (L9).

const std = @import("std");
pub const constants = @import("constants.zig");
pub const tiger = @import("tiger.zig");
pub const metal = @import("metal.zig");
pub const rdma_mod = @import("rdma.zig");
pub const arena_mod = @import("arena.zig");
pub const weights_mod = @import("weights.zig");
pub const kernels_mod = @import("kernels.zig");
pub const mm_mod = @import("multimodal.zig");
pub const tok_mod = @import("tokenizer.zig");
pub const ct = @import("chat_template.zig");
pub const srv = @import("server.zig");
pub const spec_mod = @import("speculative.zig");
pub const spec_tree = @import("spec_tree.zig");
pub const radix_mod = @import("radix_cache.zig");
pub const radix_draft_mod = @import("radix_draft_cache.zig");
pub const media_cache_mod = @import("media_cache.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;

const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
const CLOCK_MONOTONIC: i32 = 6;

pub fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

pub const MAX_DECODE_B: usize = 32;
pub const MAX_BATCH_SLOTS: usize = 4;
pub const MAX_SPLITS: usize = 64;
pub const MAX_LOGITS_B: usize = 32;
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;
pub const LOCAL_Q_HEADS: u32 = @intCast(constants.NUM_Q_HEADS / 2); // 64
pub const LOCAL_KV_HEADS: u32 = @intCast(constants.NUM_KV_HEADS / 2); // 8
pub const LOCAL_VOCAB: u32 = @intCast(constants.VOCAB_SIZE / 2); // 101024
pub const LOCAL_QKVG_DIM: u32 = @intCast(constants.QKVG_DIM / 2); // 9216
pub const LOCAL_Q_DIM: u32 = @intCast(constants.Q_DIM / 2); // 4096
pub const LOCAL_MOE_INTER: u32 = @intCast(constants.MOE_INTERMEDIATE_SIZE / 2); // 2048

// ============================================================================
// Engine Configuration & SPMD Control Messages
// ============================================================================

pub const SpecTreeMode = enum {
    off,
    on,
    auto,

    pub fn parse(s: []const u8) !SpecTreeMode {
        if (std.mem.eql(u8, s, "off")) return .off;
        if (std.mem.eql(u8, s, "on")) return .on;
        if (std.mem.eql(u8, s, "auto")) return .auto;
        return error.InvalidSpecTreeMode;
    }
};

pub const EngineConfig = struct {
    model_dir: []const u8 = constants.DEFAULT_MODEL_DIR,
    metallib_path: [:0]const u8,
    rank: u32 = 0,
    world_size: u32 = 2,
    peer_ip: [:0]const u8 = "192.168.0.1",
    rdma_port: u16 = 52666,
    dev0: [:0]const u8 = "rdma_en13",
    dev1: ?[:0]const u8 = "rdma_en4",
    dev2: ?[:0]const u8 = "rdma_en3",
    dev3: ?[:0]const u8 = "rdma_en2",
    precision: constants.PrecisionMode = .exact,
    kv_mode: constants.KvMode = .bf16,
    max_ctx: usize = 65536,
    prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    swa_extra_slots: usize = 512,
    load_multimodal: bool = true,
    load_layer_limit: ?usize = null,
    num_load_threads: usize = 8,
    /// Lever L2 toggle: split pre_expert_proj & post_expert_proj across TP ranks on decode (B==1)
    split_expert_projs_decode: bool = false,
    /// Lever L4 toggle: minimum batch M for Metal 4.1 NAX matmul2d on BF16 dense projections
    nax_min_batch: u32 = 16,
    /// Lever L4/L5 toggle: minimum batch B to use bucketed NAX MoE prefill kernels (default 9 => B > 8)
    moe_prefill_min_batch: usize = 9,
    /// Lever L5 toggle: deduplicate unique active experts in B=2..8 speculative verify
    moe_verify_dedup: bool = true,
    /// Lever L5-L6: lossless speculative decoding mode (off | pld | dflash2 | dspark | auto)
    spec_mode: spec_mod.SpecMode = .off,
    /// Lever L6: enable zero-cost O(1) PLD n-gram fast-path ahead of neural drafter
    spec_pld: bool = false,
    /// Lever L5: max draft tokens verified per cycle (1..7, default 7)
    draft_k: usize = spec_mod.MAX_DRAFT_TOKENS,
    /// Optional override directory for DFlash2 / DSpark checkpoint
    draft_model_dir: ?[]const u8 = null,
    /// Lever L9 toggle: reuse KV prefix across consecutive pure-text turns
    enable_prefix_cache: bool = false,
    /// Phase 6 Lever P6-L1: dedicated B=1 multi-row + TG-X-cached GEMV & LM Head
    gemv_b1: bool = false,
    /// Phase 6 Lever P6-L2: TG-X-cached NVFP4 MoE decode + small-NAX / vectorized B=2..8 GEMV
    moe_decode_v2: bool = false,
    /// Phase 6 Lever P6-L3: active-expert compaction + Metal 4 indirect dispatch for MoE verify/prefill
    moe_compact_indirect: bool = false,
    /// Phase 6 Lever P6-L4: pre-allocated per-layer static MTL4ArgumentTable bank
    static_argtables: bool = false,
    /// Phase 6 Lever P6-L5: optimal-tile direct-store NAX BF16, HW NAX FP8, block-16 NAX NVFP4 & 2-bar MoE prefill
    nax_v2: bool = false,
    /// Phase 6 Lever P6-L6: BQ=64, BK=64 vectorized FlashPrefill (2.25x faster)
    flash_prefill_v2: bool = false,
    /// Phase 6 Lever P6-L7a / P14-L2: load-time lossless FP8/NVFP4 quantization for DFlash2 drafter
    draft_mode: spec_mod.DraftMode = .bf16,
    /// Phase 14 Lever P14-L2: run DFlash2 TP=1 on Rank 0 only (1 CB + 0 RDMA syncs, frees 4.76 GiB on Rank 1!)
    draft_tp1: bool = false,
    /// Phase 6 Lever P6-L7b: adaptive K confidence early-exit in DFlash2 CandidateSelector
    adaptive_k: bool = false,
    /// Phase 6 Lever P6-L8: selective -fno-fast-math kernels_muse.metal reductions for exact/bf16 KLD
    precise_norms: bool = false,
    /// Phase 6 Lever P6-L9: 64-tok paged global KV pool + LRU RadixCache (text + multimodal SHA-256)
    paged_kv: bool = false,
    /// Phase 6 Lever P6-L10a: continuous batching concurrency slots (1..4; >1 auto-enables paged_kv)
    max_batch: u32 = 1,
    /// Phase 7 Lever P7-L1: barrier-free tg=64 BN=8 BF16/FP8 B=1 GEMV & LM Head (902 GB/s)
    qmv_fast: bool = false,
    /// Phase 7 Lever P7-L2: multi-row tg=64 2Rx4T/4Rx2T grouped MoE verify (-24.7% DN)
    moe_verify_v3: bool = false,
    /// Phase 7 Lever P7-L3: co-located MoE [gate; up] + uchar2 scales & fused DFlash2 QKV/GateUp/CtxKV
    fused_weights: bool = false,
    /// Phase 7 Lever P7-L5: 8-SG BM=64 MoE prefill (B>=1536) + double-buffered async GPU/RDMA prefill overlap
    prefill_v3: bool = false,
    /// Phase 9 Lever P9-L1: cross-layer causal double-buffered prefill pipeline (hides 100% of moe_down(mb1) RDMA behind Layer l+1 Attn(mb0)!)
    prefill_v4: bool = false,
    prefill_v5: bool = false,
    /// Move 37 R2: Direct-Gather BM=128 Ws[64*136] 8-SG NVFP4 & BF16 MoE prefill (contiguous mid_sorted)
    moe_prefill_seg128: bool = false,
    /// Move 37 R2: BQ=64 BK=64 8-SG Direct-KV / Direct-Page-Tensor NAX FlashPrefill v4 (BF16 KV)
    flash_prefill_v4: bool = false,
    /// Move 37 R2: Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (124 -> 1 target & 10 -> 1 draft barriers!)
    rdma_stream_pp: bool = true,
    /// Move 37 Whole-Expert EP=2: 128 whole interleaved experts/Mac, local post_expert_norm_combine, 8x less MoE RDMA!
    ep_moe: bool = false,
    /// Phase 7 Lever P7-L8: BK=64 vectorized FlashDecode v2 (1.47x-1.73x faster @ 32K-128K)
    flash_decode_v2: bool = false,
    /// Phase 7 Lever P7-L6: lossless 12-node 2-branch DFlash2 tree speculation (off | on | auto)
    spec_tree_mode: SpecTreeMode = .off,
    /// Phase 7 Lever P7-L7: 64-tok paged LRU draft KV pool mirroring RadixCache
    radix_draft_cache: bool = false,
    /// Phase 7 Lever P7-L4: batched continuous multi-user DFlash2 speculation (c2..c4)
    batched_spec: bool = false,
    /// Phase 7 Lever P7-L9: Rank-0 SHA-256 multimodal feature LRU cache + ViT 128x64 NAX v2
    mm_fast: bool = false,
    /// Phase 8 Lever P8-L1: true batched multi-slot DFlash2 propose/ingest + configurable c4 draft K
    batched_draft: bool = false,
    batched_draft_k: usize = 4, // Optimal c4 K=4 (B<=20) balances T=0.6 acceptance vs MoE verify cost!
    /// Phase 8 Lever P8-L2a: NAX lm_head (16x64 / 32x64) for M>=4 (2.08x-3.91x faster)
    lm_head_nax: bool = false,
    /// Phase 8 Lever P8-L2b: lossless draft-only FP8 lm_head for DFlash2 (0.82 GiB/rank, 2.0x-6.9x faster)
    draft_lm_fp8: bool = false,
    /// Phase 8 Lever P8-L3: shared-KV FlashDecode v2 (single KV load across B=2..12 single-slot spec/tree)
    flash_decode_shared: bool = false,
    /// Phase 10 Lever P10-L7a: 16-node 3-way early-branching lossless DFlash2 speculative tree
    spec_tree_16: bool = false,
    /// Phase 14 Lever P14-L3: MoE-aware entropy-adaptive tree budget (N in [6..16])
    spec_tree_adaptive: bool = false,
    /// Phase 14 Lever P14-L3: calibrated per-slot adaptive-K in batched c4 decode
    batched_adaptive_k: bool = false,
    /// Phase 14 Lever P14-L4: Split-K=2 NAX on N<=5120, K>=8192 for M=9..32 (A/B gated)
    bf16_sk2: bool = false,
    /// Phase 11 Lever P11-L2: UltraFusion dual-die GPU first-touch page striping on weight & KV slabs
    gpu_first_touch: bool = true,
    /// Phase 11 Lever P11-L5a: pre-warm Metal 4 pipelines at end of serve startup before /health is ready
    warmup_on_start: bool = false,
    /// Optional slab size override (0 -> arena_mod.DEFAULT_SLAB_BYTES)
    max_slab_bytes: usize = arena_mod.DEFAULT_SLAB_BYTES,
    /// Print per-segment CPU/GPU/RDMA timing breakdown on decode & prefill
    profile: bool = false,
    verbose: bool = true,

    pub inline fn usePagedKv(self: *const EngineConfig) bool {
        return self.paged_kv or self.max_batch > 1 or self.radix_draft_cache or self.batched_spec or self.batched_draft;
    }

    pub inline fn effectiveMoePrefillMinBatch(self: *const EngineConfig) usize {
        var floor = self.moe_prefill_min_batch;
        if (self.spec_tree_mode != .off or self.batched_spec) floor = @max(floor, 17);
        if (self.batched_draft) floor = @max(floor, 33);
        return floor;
    }
};

pub const ProfileBucket = struct {
    calls: u64 = 0,
    tokens: u64 = 0,
    enc_ns: u64 = 0,
    attn_gpu_ns: u64 = 0,
    attn_rdma_ns: u64 = 0,
    moe_gpu_ns: u64 = 0,
    moe_rdma_ns: u64 = 0,
    split_rdma_ns: u64 = 0,
    tail_gpu_ns: u64 = 0,

    pub fn reset(self: *ProfileBucket) void {
        self.* = .{};
    }

    pub fn print(self: *const ProfileBucket, rank: u32, label: []const u8) void {
        if (self.calls == 0) return;
        const denom: f64 = @floatFromInt(self.calls);
        const enc = @as(f64, @floatFromInt(self.enc_ns)) / 1e6 / denom;
        const ag = @as(f64, @floatFromInt(self.attn_gpu_ns)) / 1e6 / denom;
        const ar = @as(f64, @floatFromInt(self.attn_rdma_ns)) / 1e6 / denom;
        const mg = @as(f64, @floatFromInt(self.moe_gpu_ns)) / 1e6 / denom;
        const mr = @as(f64, @floatFromInt(self.moe_rdma_ns)) / 1e6 / denom;
        const sr = @as(f64, @floatFromInt(self.split_rdma_ns)) / 1e6 / denom;
        const tg = @as(f64, @floatFromInt(self.tail_gpu_ns)) / 1e6 / denom;
        const tot = enc + ag + ar + mg + mr + sr + tg;
        std.debug.print(
            "[profile] rank={d} {s} ({d} calls, {d} tok): total={d:.2}ms/call | enc={d:.2}ms | attn_gpu={d:.2}ms | attn_rdma={d:.2}ms | moe_gpu={d:.2}ms | moe_rdma={d:.2}ms | split_rdma={d:.2}ms | tail_gpu={d:.2}ms\n",
            .{ rank, label, self.calls, self.tokens, tot, enc, ag, ar, mg, mr, sr, tg },
        );
    }
};

pub const CtrlOp = enum(u32) {
    shutdown = 0,
    reset_kv = 1,
    forward_tokens = 2, // Prefill or decode from token IDs
    forward_embeds = 3, // Prefill from Rank-0 spliced BF16 embeddings (multimodal)
    draft_ingest_ctx = 4, // Ingest tapped target hidden states into draft SWA KV ring
    draft_propose = 5, // Run 5-layer TP=2 neural draft proposal (DFlash2 / DSpark)
    sync_page_table = 6, // P6-L9: sync global KV page table entries to Rank 1
    copy_swa_slot = 7, // P6-L9: copy 46 SWA layer rings from src_slot -> dst_slot
    forward_batched_decode = 8, // P6-L10a / P7-L4: B=1..16 multi-slot continuous batching decode/spec step
    forward_tree_verify = 9, // P7-L6: B=1..12 tree verification forward pass
    compact_kv_tree = 10, // P7-L6: in-place KV + tap path compaction after off-spine tree accept
    draft_copy_pages = 11, // P7-L7: copy 64-tok DFlash2 KV pages between SWA ring and RadixDraftCache pool
    draft_propose_tree = 12, // P7-L6: DFlash2 backbone + 12-node 2-branch tree proposal
    draft_propose_batched = 13, // P8-L1: batched multi-slot DFlash2 proposal (up to 4 slots in 1 pass!)
    draft_ingest_batched = 14, // P8-L1: batched multi-slot DFlash2 context ingest (up to 32 rows in 1 pass!)
    warm_gpu = 15, // Move 37 R2: Rank-1 zero-gap GPU keepalive + Layer-0 SLC pre-warm (anti-DVFS!)
};

pub const CtrlFlags = struct {
    pub const COMPUTE_LOGITS: u32 = 1 << 0; // Run final norm + lm_head on last `logits_count` tokens
    pub const SAMPLE_TOPK: u32 = 1 << 1; // Run topk_reduce_local + 528B RDMA merge
    pub const GATHER_FULL_LOGITS: u32 = 1 << 2; // Rank 1 sends FP32 local logits to Rank 0
    pub const CAPTURE_TAPS: u32 = 1 << 3; // Copy tapped target layers into spec.tap_buf inside existing CB
};

pub const CtrlHeader = extern struct {
    op: u32 = 0,
    seq_len: u32 = 0,
    pos_offset: u32 = 0,
    flags: u32 = 0,
    logits_count: u32 = 1, // Number of trailing tokens in chunk to evaluate lm_head on (1..MAX_LOGITS_B)
    slot_id: u32 = 0, // Active KV slot index (0..MAX_BATCH_SLOTS-1)
};

// ============================================================================
// Sampling Configuration & Deterministic SplitMix64 PRNG
// ============================================================================

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 42,
};

pub const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = if (seed == 0) 0x9E37_79B9_7F4A_7C15 else seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    pub fn nextF64(self: *SplitMix64) f64 {
        // Uniform in [0, 1)
        const v = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(v)) * (1.0 / 9007199254740992.0);
    }
};

// ============================================================================
// KV Cache & Reusable Activation Scratch Arenas
// ============================================================================

pub const KvLayerSlice = struct {
    k_data: GpuSlice = GpuSlice.empty,
    v_data: GpuSlice = GpuSlice.empty,
    k_scales: GpuSlice = GpuSlice.empty,
    v_scales: GpuSlice = GpuSlice.empty,
    capacity: u32 = 0,
    is_full: bool = false,
};

pub const KvCache = struct {
    arena: GpuArena,
    mode: constants.KvMode,
    max_ctx: usize,
    swa_capacity: usize,
    num_layers: usize,
    paged: bool = false,
    num_slots: usize = 1,
    num_pages: u32 = 0,
    max_pages_per_seq: u32 = 0,
    layers: [constants.NUM_LAYERS]KvLayerSlice = @splat(.{}),

    pub fn elemBytesPerHeadSlot(mode: constants.KvMode) usize {
        return switch (mode) {
            .bf16 => constants.HEAD_DIM * 2, // 128 B
            .fp8 => constants.HEAD_DIM, // 64 B
            .q4 => constants.HEAD_DIM / 2, // 32 B
        };
    }

    pub fn init(
        ctx: *metal.Context,
        mode: constants.KvMode,
        max_ctx: usize,
        swa_capacity: usize,
        num_layers: usize,
        paged: bool,
        max_batch: u32,
    ) !KvCache {
        tiger.assertAlways(max_ctx > 0 and max_ctx <= constants.MAX_POSITION_EMBEDDINGS, "valid max_ctx");
        tiger.assertAlways(swa_capacity >= constants.SLIDING_WINDOW, "swa_capacity >= SLIDING_WINDOW");
        tiger.assertAlways(max_batch >= 1 and max_batch <= MAX_BATCH_SLOTS, "max_batch in 1..4");

        const head_bytes = elemBytesPerHeadSlot(mode);
        const need_scales = (mode == .q4);
        const max_pages_per_seq: u32 = @intCast((max_ctx + radix_mod.PAGE_TOKENS - 1) / radix_mod.PAGE_TOKENS);
        // When paged, allocate MAX_BATCH_SLOTS (4) private SWA ring banks (~0.88 GiB/Mac total)
        // so both single-seq --paged-kv and --max-batch 4 preserve exact SWA-2048 windows across
        // up to 4 concurrent/alternating RadixCache branches without silent SWA drift.
        const num_slots: usize = if (paged) MAX_BATCH_SLOTS else 1;
        // Phase 18 Lever P18-L1: Pool 1.0x max_pages_per_seq (max_ctx shared tokens across all slots via
        // LRU RadixCache eviction) instead of 2.0x — saves -2.00 GiB/Mac at 64K and -8.00 GiB/Mac at 256K!
        const num_pages: u32 = if (!paged) 0 else max_pages_per_seq;

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        for (0..num_layers) |l| {
            const is_full = constants.isFullAttentionLayer(l);
            const slots: usize = if (is_full)
                (if (paged)
                    @as(usize, num_pages) * @as(usize, LOCAL_KV_HEADS) * radix_mod.PAGE_TOKENS
                else
                    @as(usize, LOCAL_KV_HEADS) * max_ctx)
            else
                num_slots * @as(usize, LOCAL_KV_HEADS) * swa_capacity;
            plan.reserveDefault(slots * head_bytes); // K
            plan.reserveDefault(slots * head_bytes); // V
            if (need_scales) {
                plan.reserveDefault(slots * 4); // K half2 scales
                plan.reserveDefault(slots * 4); // V half2 scales
            }
        }

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);

        var kv = KvCache{
            .arena = arena,
            .mode = mode,
            .max_ctx = max_ctx,
            .swa_capacity = swa_capacity,
            .num_layers = num_layers,
            .paged = paged,
            .num_slots = num_slots,
            .num_pages = num_pages,
            .max_pages_per_seq = max_pages_per_seq,
        };

        for (0..num_layers) |l| {
            const is_full = constants.isFullAttentionLayer(l);
            const slots: usize = if (is_full)
                (if (paged)
                    @as(usize, num_pages) * @as(usize, LOCAL_KV_HEADS) * radix_mod.PAGE_TOKENS
                else
                    @as(usize, LOCAL_KV_HEADS) * max_ctx)
            else
                num_slots * @as(usize, LOCAL_KV_HEADS) * swa_capacity;
            const cap_u32: u32 = if (is_full)
                (if (paged) num_pages * @as(u32, @intCast(radix_mod.PAGE_TOKENS)) else @intCast(max_ctx))
            else
                @intCast(swa_capacity);
            kv.layers[l] = .{
                .k_data = kv.arena.allocDefault(slots * head_bytes),
                .v_data = kv.arena.allocDefault(slots * head_bytes),
                .k_scales = if (need_scales) kv.arena.allocDefault(slots * 4) else GpuSlice.empty,
                .v_scales = if (need_scales) kv.arena.allocDefault(slots * 4) else GpuSlice.empty,
                .capacity = cap_u32,
                .is_full = is_full,
            };
        }
        try kv.arena.commit(ctx);
        return kv;
    }

    /// Copies all 46 SWA-2048 layer ring slices from `src_slot` to `dst_slot` in unified shared memory.
    pub fn copySwaSlot(self: *KvCache, src_slot: u32, dst_slot: u32) void {
        if (src_slot == dst_slot) return;
        tiger.assertAlways(src_slot < self.num_slots and dst_slot < self.num_slots, "copySwaSlot bounds");
        const head_bytes = elemBytesPerHeadSlot(self.mode);
        const slot_head_slots = @as(usize, LOCAL_KV_HEADS) * self.swa_capacity;
        const data_stride = slot_head_slots * head_bytes;
        const scale_stride = slot_head_slots * 4;
        const src_d = @as(usize, src_slot) * data_stride;
        const dst_d = @as(usize, dst_slot) * data_stride;
        const src_s = @as(usize, src_slot) * scale_stride;
        const dst_s = @as(usize, dst_slot) * scale_stride;

        for (0..self.num_layers) |l| {
            const kvl = &self.layers[l];
            if (kvl.is_full) continue;
            const kb = kvl.k_data.asBytes();
            const vb = kvl.v_data.asBytes();
            @memcpy(kb[dst_d .. dst_d + data_stride], kb[src_d .. src_d + data_stride]);
            @memcpy(vb[dst_d .. dst_d + data_stride], vb[src_d .. src_d + data_stride]);
            if (!kvl.k_scales.isEmpty()) {
                const ks = kvl.k_scales.asBytes();
                const vs = kvl.v_scales.asBytes();
                @memcpy(ks[dst_s .. dst_s + scale_stride], ks[src_s .. src_s + scale_stride]);
                @memcpy(vs[dst_s .. dst_s + scale_stride], vs[src_s .. src_s + scale_stride]);
            }
        }
    }

    pub fn deinit(self: *KvCache, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
    }

    pub fn totalBytes(self: *const KvCache) usize {
        return self.arena.total_capacity;
    }
};

pub const ScratchBuffers = struct {
    arena: GpuArena,
    max_chunk: usize,

    token_ids: GpuSlice = GpuSlice.empty, // [M] u32
    h_a: GpuSlice = GpuSlice.empty, // [M, 8192] f32
    h_b: GpuSlice = GpuSlice.empty, // [M, 8192] f32
    norm_buf: GpuSlice = GpuSlice.empty, // [M, 8192] bf16
    qkvg_buf: GpuSlice = GpuSlice.empty, // [M, 9216] bf16
    q_buf: GpuSlice = GpuSlice.empty, // [M, 4096] bf16
    attn_out: GpuSlice = GpuSlice.empty, // [M, 4096] bf16
    branch_buf: GpuSlice = GpuSlice.empty, // [M, 8192] bf16
    router_logits: GpuSlice = GpuSlice.empty, // [M, 256] f32
    expert_inds: GpuSlice = GpuSlice.empty, // [M, 8] u32
    expert_weights: GpuSlice = GpuSlice.empty, // [M, 8] f32
    expert_offsets: GpuSlice = GpuSlice.empty, // [2*256 + 2] u32 (offsets + compact active_experts)
    moe_indirect_args: GpuSlice = GpuSlice.empty, // 32 B (2x 16-byte aligned indirect dispatch args)
    moe_work_tiles: GpuSlice = GpuSlice.empty, // [1 + max_tiles] uint2 for P15-L1 flat tile-parallel MoE prefill
    sorted_routes: GpuSlice = GpuSlice.empty, // [M * 8] u32
    moe_pre_raw: GpuSlice = GpuSlice.empty, // [M, 4096] bf16
    moe_pre_norm: GpuSlice = GpuSlice.empty, // [M, 4096] bf16
    moe_mid: GpuSlice = GpuSlice.empty, // [M * 8, 2048] bf16
    moe_down: GpuSlice = GpuSlice.empty, // [M * 8, 4096] bf16
    moe_combined: GpuSlice = GpuSlice.empty, // [M, 4096] bf16
    splitk_partial_o: GpuSlice = GpuSlice.empty, // [MAX_DECODE_B, MAX_SPLITS, 64, 64] f32
    splitk_partial_ml: GpuSlice = GpuSlice.empty, // [MAX_DECODE_B, MAX_SPLITS, 64] float2
    logits_local: GpuSlice = GpuSlice.empty, // [MAX_LOGITS_B, 101024] f32
    topk_local: GpuSlice = GpuSlice.empty, // [MAX_LOGITS_B] LocalTopKOutput
    half_act_buf: GpuSlice = GpuSlice.empty, // [M, 8192] fp16 scratch for hardware FP8 NAX
    sk2_partials: GpuSlice = GpuSlice.empty, // [4, 32, 9216] f32 scratch for Split-K=2/4 NAX (4.72 MiB)
    page_table: GpuSlice = GpuSlice.empty, // [MAX_BATCH_SLOTS * max_pages_per_seq] u32 (P6-L9)
    seq_slots: GpuSlice = GpuSlice.empty, // [MAX_DECODE_B] u32 (P6-L10a)
    seq_pos: GpuSlice = GpuSlice.empty, // [MAX_DECODE_B] u32 (P6-L10a)
    max_pages_per_seq: usize = 0,
    max_ephem_chunk: usize = 0,
    dummy_zero: GpuSlice = GpuSlice.empty, // 256 B zero sentinel

    pub fn init(ctx: *metal.Context, max_chunk: usize, max_ephem_chunk: usize, max_ctx: usize, need_fp8_act: bool) !ScratchBuffers {
        return initEx(ctx, max_chunk, max_ephem_chunk, max_ctx, need_fp8_act, false);
    }

    pub fn initEx(ctx: *metal.Context, max_chunk: usize, max_ephem_chunk: usize, max_ctx: usize, need_fp8_act: bool, ep_moe: bool) !ScratchBuffers {
        tiger.assertAlways(max_chunk >= MAX_DECODE_B, "max_chunk >= MAX_DECODE_B");
        tiger.assertAlways(max_ephem_chunk >= MAX_DECODE_B and max_ephem_chunk <= max_chunk, "valid max_ephem_chunk");
        const M = max_chunk;
        const Me = max_ephem_chunk;
        const H = constants.HIDDEN_SIZE;
        const MH = constants.MOE_HIDDEN_SIZE;
        const moe_inter_sc: usize = if (ep_moe) constants.MOE_INTERMEDIATE_SIZE else LOCAL_MOE_INTER;
        const moe_down_rows: usize = if (ep_moe) Me else M;
        const moe_comb_rows: usize = if (ep_moe) M else Me;
        const max_pages_per_seq = @max(@as(usize, 1), (max_ctx + radix_mod.PAGE_TOKENS - 1) / radix_mod.PAGE_TOKENS);
        const half_act_bytes: usize = if (need_fp8_act) (Me * H * 2) else 256;

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        plan.reserveDefault(M * 4); // token_ids
        plan.reserveDefault(M * H * 4); // h_a
        plan.reserveDefault(M * H * 4); // h_b
        plan.reserveDefault(M * H * 2); // norm_buf
        plan.reserveDefault(Me * LOCAL_QKVG_DIM * 2); // qkvg_buf (ephemeral within 1 micro-batch CB)
        plan.reserveDefault(Me * LOCAL_Q_DIM * 2); // q_buf (ephemeral)
        plan.reserveDefault(Me * LOCAL_Q_DIM * 2); // attn_out (ephemeral)
        plan.reserveDefault(M * H * 2); // branch_buf (double-buffered across RDMA)
        plan.reserveDefault(Me * constants.NUM_EXPERTS * 4); // router_logits (ephemeral)
        plan.reserveDefault(Me * constants.TOP_K * 4); // expert_inds (ephemeral)
        plan.reserveDefault(M * constants.TOP_K * 4); // expert_weights (live B0->C0)
        plan.reserveDefault((2 * constants.NUM_EXPERTS + 2) * 4); // expert_offsets + active_experts
        const max_work_tiles: usize = @max(@as(usize, 1024), constants.NUM_EXPERTS + (Me * constants.TOP_K) / 64 + 2);
        plan.reserveDefault(32); // moe_indirect_args (2x 16B)
        plan.reserveDefault(max_work_tiles * 8); // moe_work_tiles (P15-L1 flat MoE prefill)
        plan.reserveDefault(Me * constants.TOP_K * 4); // sorted_routes (ephemeral)
        plan.reserveDefault(Me * MH * 2); // moe_pre_raw (ephemeral)
        plan.reserveDefault(Me * MH * 2); // moe_pre_norm (ephemeral)
        plan.reserveDefault(Me * constants.TOP_K * moe_inter_sc * 2); // moe_mid (ephemeral)
        plan.reserveDefault(moe_down_rows * constants.TOP_K * MH * 2); // moe_down
        plan.reserveDefault(moe_comb_rows * MH * 2); // moe_combined
        plan.reserveDefault(MAX_DECODE_B * MAX_SPLITS * LOCAL_Q_HEADS * constants.HEAD_DIM * 4); // splitk_partial_o
        plan.reserveDefault(MAX_DECODE_B * MAX_SPLITS * LOCAL_Q_HEADS * 8); // splitk_partial_ml
        plan.reserveDefault(MAX_LOGITS_B * LOCAL_VOCAB * 4); // logits_local
        plan.reserveDefault(MAX_LOGITS_B * @sizeOf(kernels_mod.LocalTopKOutput)); // topk_local
        plan.reserveDefault(half_act_bytes); // half_act_buf (FP16 activation scratch for HW FP8 NAX only)
        plan.reserveDefault(4 * MAX_DECODE_B * LOCAL_QKVG_DIM * 4); // sk2_partials (Split-K=2/4 NAX, 4.72 MiB)
        plan.reserveDefault(MAX_BATCH_SLOTS * max_pages_per_seq * 4); // page_table
        plan.reserveDefault(MAX_DECODE_B * 4); // seq_slots
        plan.reserveDefault(MAX_DECODE_B * 4); // seq_pos
        plan.reserveDefault(256); // dummy_zero

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);

        var sb = ScratchBuffers{
            .arena = arena,
            .max_chunk = max_chunk,
            .max_pages_per_seq = max_pages_per_seq,
            .max_ephem_chunk = max_ephem_chunk,
        };
        sb.token_ids = sb.arena.allocDefault(M * 4);
        sb.h_a = sb.arena.allocDefault(M * H * 4);
        sb.h_b = sb.arena.allocDefault(M * H * 4);
        sb.norm_buf = sb.arena.allocDefault(M * H * 2);
        sb.qkvg_buf = sb.arena.allocDefault(Me * LOCAL_QKVG_DIM * 2);
        sb.q_buf = sb.arena.allocDefault(Me * LOCAL_Q_DIM * 2);
        sb.attn_out = sb.arena.allocDefault(Me * LOCAL_Q_DIM * 2);
        sb.branch_buf = sb.arena.allocDefault(M * H * 2);
        sb.router_logits = sb.arena.allocDefault(Me * constants.NUM_EXPERTS * 4);
        sb.expert_inds = sb.arena.allocDefault(Me * constants.TOP_K * 4);
        sb.expert_weights = sb.arena.allocDefault(M * constants.TOP_K * 4);
        sb.expert_offsets = sb.arena.allocDefault((2 * constants.NUM_EXPERTS + 2) * 4);
        sb.moe_indirect_args = sb.arena.allocDefault(32);
        sb.moe_work_tiles = sb.arena.allocDefault(max_work_tiles * 8);
        sb.sorted_routes = sb.arena.allocDefault(Me * constants.TOP_K * 4);
        sb.moe_pre_raw = sb.arena.allocDefault(Me * MH * 2);
        sb.moe_pre_norm = sb.arena.allocDefault(Me * MH * 2);
        sb.moe_mid = sb.arena.allocDefault(Me * constants.TOP_K * moe_inter_sc * 2);
        sb.moe_down = sb.arena.allocDefault(moe_down_rows * constants.TOP_K * MH * 2);
        sb.moe_combined = sb.arena.allocDefault(moe_comb_rows * MH * 2);
        sb.splitk_partial_o = sb.arena.allocDefault(MAX_DECODE_B * MAX_SPLITS * LOCAL_Q_HEADS * constants.HEAD_DIM * 4);
        sb.splitk_partial_ml = sb.arena.allocDefault(MAX_DECODE_B * MAX_SPLITS * LOCAL_Q_HEADS * 8);
        sb.logits_local = sb.arena.allocDefault(MAX_LOGITS_B * LOCAL_VOCAB * 4);
        sb.topk_local = sb.arena.allocDefault(MAX_LOGITS_B * @sizeOf(kernels_mod.LocalTopKOutput));
        sb.half_act_buf = sb.arena.allocDefault(half_act_bytes);
        sb.sk2_partials = sb.arena.allocDefault(4 * MAX_DECODE_B * LOCAL_QKVG_DIM * 4);
        sb.page_table = sb.arena.allocDefault(MAX_BATCH_SLOTS * max_pages_per_seq * 4);
        sb.seq_slots = sb.arena.allocDefault(MAX_DECODE_B * 4);
        sb.seq_pos = sb.arena.allocDefault(MAX_DECODE_B * 4);
        sb.dummy_zero = sb.arena.allocDefault(256);
        @memset(sb.page_table.asBytes(), 0);
        @memset(sb.seq_slots.asBytes(), 0);
        @memset(sb.seq_pos.asBytes(), 0);
        @memset(sb.dummy_zero.asBytes(), 0);

        try sb.arena.commit(ctx);
        return sb;
    }

    pub fn deinit(self: *ScratchBuffers, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
    }
};

// ============================================================================
// Phase 6 Lever P6-L4: Pre-Allocated Per-Layer Static MTL4ArgumentTable Bank
// ============================================================================

pub const LayerArgTables = struct {
    at_qkvg: metal.ArgTable,
    at_qk_rope: metal.ArgTable,
    at_flash_dec: metal.ArgTable,
    at_flash_splitk: metal.ArgTable,
    at_o_proj: metal.ArgTable,
    at_attn_nan: metal.ArgTable,
    at_router: metal.ArgTable,
    at_pre_exp: metal.ArgTable,
    at_routing: metal.ArgTable,
    at_pre_exp_norm: metal.ArgTable,
    at_moe_gu_dec: metal.ArgTable,
    at_moe_dn_dec: metal.ArgTable,
    at_moe_gu_bat: metal.ArgTable,
    at_moe_dn_bat: metal.ArgTable,
    at_post_combine: metal.ArgTable,
    at_post_exp: metal.ArgTable,
    at_ffn_nan: metal.ArgTable,

    fn bindLinear(at: metal.ArgTable, w: *const weights_mod.LinearWeight, x_addr: u64, y_addr: u64) void {
        at.setAddr(0, x_addr);
        at.setAddr(1, w.data.gpu_addr);
        switch (w.format) {
            .bf16 => at.setAddr(2, y_addr),
            .fp8 => {
                at.setAddr(2, w.scale.gpu_addr);
                at.setAddr(3, y_addr);
            },
            .nvfp4 => {
                at.setAddr(2, w.scale.gpu_addr);
                at.setAddr(3, w.scale2.gpu_addr);
                at.setAddr(4, y_addr);
            },
        }
    }

    pub inline fn linearDstSlot(fmt: weights_mod.WeightFormat) u32 {
        return switch (fmt) {
            .bf16 => 2,
            .fp8 => 3,
            .nvfp4 => 4,
        };
    }

    pub inline fn linearParamSlot(fmt: weights_mod.WeightFormat) u32 {
        return switch (fmt) {
            .bf16 => 3,
            .fp8 => 4,
            .nvfp4 => 5,
        };
    }

    pub fn initLayer(
        ctx: *metal.Context,
        weights: *const weights_mod.ModelWeights,
        kv: *const KvCache,
        scratch: *const ScratchBuffers,
        default_o_dst: u64,
        default_moe_dst: u64,
        l: usize,
    ) !LayerArgTables {
        const lw = &weights.layers[l];
        const kvl = &kv.layers[l];
        const dummy = scratch.dummy_zero.gpu_addr;
        const k_sc = if (kvl.k_scales.isEmpty()) dummy else kvl.k_scales.gpu_addr;
        const v_sc = if (kvl.v_scales.isEmpty()) dummy else kvl.v_scales.gpu_addr;
        const next_norm = if (l + 1 < weights.num_loaded_layers) weights.layers[l + 1].input_layernorm.gpu_addr else dummy;

        const at_qkvg = try ctx.argTable(8);
        errdefer at_qkvg.deinit();
        bindLinear(at_qkvg, &lw.qkvg_proj, scratch.norm_buf.gpu_addr, scratch.qkvg_buf.gpu_addr);

        const at_qk_rope = try ctx.argTable(8);
        errdefer at_qk_rope.deinit();
        at_qk_rope.setAddr(0, scratch.qkvg_buf.gpu_addr);
        at_qk_rope.setAddr(1, scratch.q_buf.gpu_addr);
        at_qk_rope.setAddr(2, kvl.k_data.gpu_addr);
        at_qk_rope.setAddr(3, kvl.v_data.gpu_addr);
        at_qk_rope.setAddr(4, k_sc);
        at_qk_rope.setAddr(5, v_sc);

        const at_flash_dec = try ctx.argTable(8);
        errdefer at_flash_dec.deinit();
        at_flash_dec.setAddr(0, scratch.q_buf.gpu_addr);
        at_flash_dec.setAddr(1, kvl.k_data.gpu_addr);
        at_flash_dec.setAddr(2, kvl.v_data.gpu_addr);
        at_flash_dec.setAddr(3, k_sc);
        at_flash_dec.setAddr(4, v_sc);
        at_flash_dec.setAddr(5, scratch.qkvg_buf.gpu_addr);
        at_flash_dec.setAddr(6, scratch.attn_out.gpu_addr);

        const at_flash_splitk = try ctx.argTable(8);
        errdefer at_flash_splitk.deinit();
        at_flash_splitk.setAddr(0, scratch.q_buf.gpu_addr);
        at_flash_splitk.setAddr(1, kvl.k_data.gpu_addr);
        at_flash_splitk.setAddr(2, kvl.v_data.gpu_addr);
        at_flash_splitk.setAddr(3, k_sc);
        at_flash_splitk.setAddr(4, v_sc);
        at_flash_splitk.setAddr(5, scratch.splitk_partial_o.gpu_addr);
        at_flash_splitk.setAddr(6, scratch.splitk_partial_ml.gpu_addr);

        const at_o_proj = try ctx.argTable(8);
        errdefer at_o_proj.deinit();
        bindLinear(at_o_proj, &lw.o_proj, scratch.attn_out.gpu_addr, default_o_dst);

        const at_attn_nan = try ctx.argTable(10);
        errdefer at_attn_nan.deinit();
        at_attn_nan.setAddr(0, scratch.branch_buf.gpu_addr);
        at_attn_nan.setAddr(1, scratch.h_a.gpu_addr);
        at_attn_nan.setAddr(2, lw.add_attn_alpha.gpu_addr);
        at_attn_nan.setAddr(3, lw.add_attn_beta.gpu_addr);
        at_attn_nan.setAddr(4, dummy);
        at_attn_nan.setAddr(5, lw.pre_feedforward_layernorm.gpu_addr);
        at_attn_nan.setAddr(6, scratch.h_b.gpu_addr);
        at_attn_nan.setAddr(7, scratch.norm_buf.gpu_addr);

        const at_router = try ctx.argTable(4);
        errdefer at_router.deinit();
        at_router.setAddr(0, scratch.norm_buf.gpu_addr);
        at_router.setAddr(1, lw.router_weight.gpu_addr);
        at_router.setAddr(2, scratch.router_logits.gpu_addr);

        const at_pre_exp = try ctx.argTable(8);
        errdefer at_pre_exp.deinit();
        bindLinear(at_pre_exp, &lw.pre_expert_proj, scratch.norm_buf.gpu_addr, scratch.moe_pre_raw.gpu_addr);

        const at_routing = try ctx.argTable(6);
        errdefer at_routing.deinit();
        at_routing.setAddr(0, scratch.router_logits.gpu_addr);
        at_routing.setAddr(1, lw.router_bias.gpu_addr);
        at_routing.setAddr(2, scratch.expert_inds.gpu_addr);
        at_routing.setAddr(3, scratch.expert_weights.gpu_addr);

        const at_pre_exp_norm = try ctx.argTable(4);
        errdefer at_pre_exp_norm.deinit();
        at_pre_exp_norm.setAddr(0, scratch.moe_pre_raw.gpu_addr);
        at_pre_exp_norm.setAddr(1, lw.pre_expert_norm.gpu_addr);
        at_pre_exp_norm.setAddr(2, scratch.moe_pre_norm.gpu_addr);

        const at_moe_gu_dec = try ctx.argTable(12);
        errdefer at_moe_gu_dec.deinit();
        const at_moe_dn_dec = try ctx.argTable(8);
        errdefer at_moe_dn_dec.deinit();
        const at_moe_gu_bat = try ctx.argTable(12);
        errdefer at_moe_gu_bat.deinit();
        const at_moe_dn_bat = try ctx.argTable(10);
        errdefer at_moe_dn_bat.deinit();

        at_moe_gu_dec.setAddr(0, scratch.moe_pre_norm.gpu_addr);
        at_moe_gu_dec.setAddr(1, scratch.expert_inds.gpu_addr);
        at_moe_dn_dec.setAddr(0, scratch.moe_mid.gpu_addr);
        at_moe_dn_dec.setAddr(1, scratch.expert_inds.gpu_addr);
        at_moe_gu_bat.setAddr(0, scratch.moe_pre_norm.gpu_addr);
        at_moe_gu_bat.setAddr(1, scratch.expert_offsets.gpu_addr);
        at_moe_gu_bat.setAddr(2, scratch.sorted_routes.gpu_addr);
        at_moe_dn_bat.setAddr(0, scratch.moe_mid.gpu_addr);
        at_moe_dn_bat.setAddr(1, scratch.expert_offsets.gpu_addr);
        at_moe_dn_bat.setAddr(2, scratch.sorted_routes.gpu_addr);

        switch (lw.experts.format) {
            .nvfp4 => {
                at_moe_gu_dec.setAddr(2, lw.experts.gate_data.gpu_addr);
                at_moe_gu_dec.setAddr(3, lw.experts.gate_scale.gpu_addr);
                at_moe_gu_dec.setAddr(4, lw.experts.gate_scale2.gpu_addr);
                at_moe_gu_dec.setAddr(5, lw.experts.up_data.gpu_addr);
                at_moe_gu_dec.setAddr(6, lw.experts.up_scale.gpu_addr);
                at_moe_gu_dec.setAddr(7, lw.experts.up_scale2.gpu_addr);
                at_moe_gu_dec.setAddr(8, scratch.moe_mid.gpu_addr);

                at_moe_dn_dec.setAddr(2, lw.experts.down_data.gpu_addr);
                at_moe_dn_dec.setAddr(3, lw.experts.down_scale.gpu_addr);
                at_moe_dn_dec.setAddr(4, lw.experts.down_scale2.gpu_addr);
                at_moe_dn_dec.setAddr(5, default_moe_dst);

                at_moe_gu_bat.setAddr(3, lw.experts.gate_data.gpu_addr);
                at_moe_gu_bat.setAddr(4, lw.experts.gate_scale.gpu_addr);
                at_moe_gu_bat.setAddr(5, lw.experts.gate_scale2.gpu_addr);
                at_moe_gu_bat.setAddr(6, lw.experts.up_data.gpu_addr);
                at_moe_gu_bat.setAddr(7, lw.experts.up_scale.gpu_addr);
                at_moe_gu_bat.setAddr(8, lw.experts.up_scale2.gpu_addr);
                at_moe_gu_bat.setAddr(9, scratch.moe_mid.gpu_addr);

                at_moe_dn_bat.setAddr(3, lw.experts.down_data.gpu_addr);
                at_moe_dn_bat.setAddr(4, lw.experts.down_scale.gpu_addr);
                at_moe_dn_bat.setAddr(5, lw.experts.down_scale2.gpu_addr);
                at_moe_dn_bat.setAddr(6, default_moe_dst);
            },
            .bf16 => {
                at_moe_gu_dec.setAddr(2, lw.experts.gate_data.gpu_addr);
                at_moe_gu_dec.setAddr(3, lw.experts.up_data.gpu_addr);
                at_moe_gu_dec.setAddr(4, scratch.moe_mid.gpu_addr);

                at_moe_dn_dec.setAddr(2, lw.experts.down_data.gpu_addr);
                at_moe_dn_dec.setAddr(3, default_moe_dst);

                at_moe_gu_bat.setAddr(3, lw.experts.gate_data.gpu_addr);
                at_moe_gu_bat.setAddr(4, lw.experts.up_data.gpu_addr);
                at_moe_gu_bat.setAddr(5, scratch.moe_mid.gpu_addr);

                at_moe_dn_bat.setAddr(3, lw.experts.down_data.gpu_addr);
                at_moe_dn_bat.setAddr(4, default_moe_dst);
            },
            .fp8 => {
                at_moe_gu_dec.setAddr(2, lw.experts.gate_data.gpu_addr);
                at_moe_gu_dec.setAddr(3, lw.experts.gate_scale.gpu_addr);
                at_moe_gu_dec.setAddr(4, lw.experts.up_data.gpu_addr);
                at_moe_gu_dec.setAddr(5, lw.experts.up_scale.gpu_addr);
                at_moe_gu_dec.setAddr(6, scratch.moe_mid.gpu_addr);

                at_moe_dn_dec.setAddr(2, lw.experts.down_data.gpu_addr);
                at_moe_dn_dec.setAddr(3, lw.experts.down_scale.gpu_addr);
                at_moe_dn_dec.setAddr(4, default_moe_dst);

                at_moe_gu_bat.setAddr(3, lw.experts.gate_data.gpu_addr);
                at_moe_gu_bat.setAddr(4, lw.experts.gate_scale.gpu_addr);
                at_moe_gu_bat.setAddr(5, lw.experts.up_data.gpu_addr);
                at_moe_gu_bat.setAddr(6, lw.experts.up_scale.gpu_addr);
                at_moe_gu_bat.setAddr(7, scratch.moe_mid.gpu_addr);

                at_moe_dn_bat.setAddr(3, lw.experts.down_data.gpu_addr);
                at_moe_dn_bat.setAddr(4, lw.experts.down_scale.gpu_addr);
                at_moe_dn_bat.setAddr(5, default_moe_dst);
            },
        }

        const at_post_combine = try ctx.argTable(6);
        errdefer at_post_combine.deinit();
        at_post_combine.setAddr(0, scratch.moe_down.gpu_addr);
        at_post_combine.setAddr(1, scratch.expert_weights.gpu_addr);
        at_post_combine.setAddr(2, lw.post_expert_norm.gpu_addr);
        at_post_combine.setAddr(3, scratch.moe_combined.gpu_addr);

        const at_post_exp = try ctx.argTable(8);
        errdefer at_post_exp.deinit();
        bindLinear(at_post_exp, &lw.post_expert_proj, scratch.moe_combined.gpu_addr, scratch.branch_buf.gpu_addr);

        const at_ffn_nan = try ctx.argTable(10);
        errdefer at_ffn_nan.deinit();
        at_ffn_nan.setAddr(0, scratch.branch_buf.gpu_addr);
        at_ffn_nan.setAddr(1, scratch.h_b.gpu_addr);
        at_ffn_nan.setAddr(2, lw.add_ffn_alpha.gpu_addr);
        at_ffn_nan.setAddr(3, lw.add_ffn_beta.gpu_addr);
        at_ffn_nan.setAddr(4, lw.post_feedforward_layernorm.gpu_addr);
        at_ffn_nan.setAddr(5, next_norm);
        at_ffn_nan.setAddr(6, scratch.h_a.gpu_addr);
        at_ffn_nan.setAddr(7, scratch.norm_buf.gpu_addr);

        return .{
            .at_qkvg = at_qkvg,
            .at_qk_rope = at_qk_rope,
            .at_flash_dec = at_flash_dec,
            .at_flash_splitk = at_flash_splitk,
            .at_o_proj = at_o_proj,
            .at_attn_nan = at_attn_nan,
            .at_router = at_router,
            .at_pre_exp = at_pre_exp,
            .at_routing = at_routing,
            .at_pre_exp_norm = at_pre_exp_norm,
            .at_moe_gu_dec = at_moe_gu_dec,
            .at_moe_dn_dec = at_moe_dn_dec,
            .at_moe_gu_bat = at_moe_gu_bat,
            .at_moe_dn_bat = at_moe_dn_bat,
            .at_post_combine = at_post_combine,
            .at_post_exp = at_post_exp,
            .at_ffn_nan = at_ffn_nan,
        };
    }

    pub fn deinit(self: *LayerArgTables) void {
        self.at_qkvg.deinit();
        self.at_qk_rope.deinit();
        self.at_flash_dec.deinit();
        self.at_flash_splitk.deinit();
        self.at_o_proj.deinit();
        self.at_attn_nan.deinit();
        self.at_router.deinit();
        self.at_pre_exp.deinit();
        self.at_routing.deinit();
        self.at_pre_exp_norm.deinit();
        self.at_moe_gu_dec.deinit();
        self.at_moe_dn_dec.deinit();
        self.at_moe_gu_bat.deinit();
        self.at_moe_dn_bat.deinit();
        self.at_post_combine.deinit();
        self.at_post_exp.deinit();
        self.at_ffn_nan.deinit();
    }
};

pub const LayerArgBank = struct {
    allocator: Allocator,
    layers: []LayerArgTables,
    at_flash_reduce: metal.ArgTable,
    at_buckets: metal.ArgTable,
    at_buckets_compact: metal.ArgTable,
    default_o_dst: u64,
    default_moe_dst: u64,
    cur_o_dst: u64,
    cur_moe_dst: u64,

    pub fn init(
        allocator: Allocator,
        ctx: *metal.Context,
        weights: *const weights_mod.ModelWeights,
        kv: *const KvCache,
        scratch: *const ScratchBuffers,
        zc_send: ?metal.Buffer,
    ) !LayerArgBank {
        const default_o_dst = if (zc_send) |b| b.gpuAddr() else scratch.branch_buf.gpu_addr;
        const default_moe_dst = if (zc_send) |b| b.gpuAddr() else scratch.moe_down.gpu_addr;

        const at_flash_reduce = try ctx.argTable(6);
        errdefer at_flash_reduce.deinit();
        at_flash_reduce.setAddr(0, scratch.splitk_partial_o.gpu_addr);
        at_flash_reduce.setAddr(1, scratch.splitk_partial_ml.gpu_addr);
        at_flash_reduce.setAddr(2, scratch.qkvg_buf.gpu_addr);
        at_flash_reduce.setAddr(3, scratch.attn_out.gpu_addr);

        const at_buckets = try ctx.argTable(4);
        errdefer at_buckets.deinit();
        at_buckets.setAddr(0, scratch.expert_inds.gpu_addr);
        at_buckets.setAddr(1, scratch.expert_offsets.gpu_addr);
        at_buckets.setAddr(2, scratch.sorted_routes.gpu_addr);

        const at_buckets_compact = try ctx.argTable(6);
        errdefer at_buckets_compact.deinit();
        at_buckets_compact.setAddr(0, scratch.expert_inds.gpu_addr);
        at_buckets_compact.setAddr(1, scratch.expert_offsets.gpu_addr);
        at_buckets_compact.setAddr(2, scratch.sorted_routes.gpu_addr);
        at_buckets_compact.setAddr(3, scratch.moe_indirect_args.gpu_addr);

        const layers = try allocator.alloc(LayerArgTables, weights.num_loaded_layers);
        errdefer allocator.free(layers);

        var built: usize = 0;
        errdefer for (0..built) |j| layers[j].deinit();
        for (0..weights.num_loaded_layers) |l| {
            layers[l] = try LayerArgTables.initLayer(ctx, weights, kv, scratch, default_o_dst, default_moe_dst, l);
            built += 1;
        }

        return .{
            .allocator = allocator,
            .layers = layers,
            .at_flash_reduce = at_flash_reduce,
            .at_buckets = at_buckets,
            .at_buckets_compact = at_buckets_compact,
            .default_o_dst = default_o_dst,
            .default_moe_dst = default_moe_dst,
            .cur_o_dst = default_o_dst,
            .cur_moe_dst = default_moe_dst,
        };
    }

    pub fn deinit(self: *LayerArgBank) void {
        for (self.layers) |*lt| lt.deinit();
        self.allocator.free(self.layers);
        self.at_flash_reduce.deinit();
        self.at_buckets.deinit();
        self.at_buckets_compact.deinit();
    }

    /// Ensures o_proj & moe_down destination slots match current step's zero-copy eligibility (only mutates on mode transition!)
    pub fn syncDynamicDsts(self: *LayerArgBank, weights: *const weights_mod.ModelWeights, o_dst: u64, moe_dst: u64) void {
        if (self.cur_o_dst != o_dst) {
            for (self.layers, 0..) |*lt, l| {
                lt.at_o_proj.setAddr(LayerArgTables.linearDstSlot(weights.layers[l].o_proj.format), o_dst);
            }
            self.cur_o_dst = o_dst;
        }
        if (self.cur_moe_dst != moe_dst) {
            for (self.layers, 0..) |*lt, l| {
                const fmt = weights.layers[l].experts.format;
                const dec_slot: u32 = switch (fmt) {
                    .nvfp4 => 5,
                    .bf16 => 3,
                    .fp8 => 4,
                };
                const bat_slot: u32 = dec_slot + 1;
                lt.at_moe_dn_dec.setAddr(dec_slot, moe_dst);
                lt.at_moe_dn_bat.setAddr(bat_slot, moe_dst);
            }
            self.cur_moe_dst = moe_dst;
        }
    }
};

// ============================================================================
// Vision / Audio Weight Pointer Adapters
// ============================================================================

fn buildVisionPtrs(vw: *const weights_mod.VisionWeights) mm_mod.VisionWeightPtrs {
    var out = mm_mod.VisionWeightPtrs{
        .patch_embedding_w = vw.patch_embedding.gpu_addr,
        .position_embedding_table_w = vw.position_embedding_table.gpu_addr,
        .ln_pre_w = vw.ln_pre_weight.gpu_addr,
        .ln_pre_b = vw.ln_pre_bias.gpu_addr,
        .ln_post_w = vw.ln_post_weight.gpu_addr,
        .ln_post_b = vw.ln_post_bias.gpu_addr,
        .adapter_fc1_w = vw.adapter_fc1.gpu_addr,
        .adapter_fc2_w = vw.adapter_fc2.gpu_addr,
        .vision_projection_w = vw.vision_projection.gpu_addr,
        .use_ij_pos_encoding = false,
        .rope_interleaved = true, // weights.zig pre-interleaves fused qkv_weight/qkv_bias
    };
    for (0..constants.VISION_LAYERS) |vl| {
        const src = &vw.layers[vl];
        out.layers[vl] = .{
            .norm1_w = src.norm1_weight.gpu_addr,
            .norm1_b = src.norm1_bias.gpu_addr,
            .qkv_w = src.qkv_weight.gpu_addr,
            .qkv_b = src.qkv_bias.gpu_addr,
            .proj_w = src.proj_weight.gpu_addr,
            .proj_b = src.proj_bias.gpu_addr,
            .norm2_w = src.norm2_weight.gpu_addr,
            .norm2_b = src.norm2_bias.gpu_addr,
            .fc1_w = src.fc1_weight.gpu_addr,
            .fc1_b = src.fc1_bias.gpu_addr,
            .fc2_w = src.fc2_weight.gpu_addr,
            .fc2_b = src.fc2_bias.gpu_addr,
        };
    }
    return out;
}

fn buildAudioPtrs(aw: *const weights_mod.AudioWeights) mm_mod.AudioWeightPtrs {
    var out = mm_mod.AudioWeightPtrs{
        .norm_w = aw.norm_weight.gpu_addr,
        .proj_w = aw.proj_weight.gpu_addr,
        .proj_b = aw.proj_bias.gpu_addr,
        .post_proj_norm_w = aw.post_proj_norm_weight.gpu_addr,
    };
    for (0..constants.AUDIO_STAGES) |s| {
        const src = &aw.stages[s];
        var dst = &out.stages[s];
        dst.patch_proj_w = src.patch_proj_weight.gpu_addr;
        dst.patch_proj_b = src.patch_proj_bias.gpu_addr;
        dst.patch_norm_w = src.patch_norm_weight.gpu_addr;
        for (0..2) |b| {
            const cb = &src.conv_blocks[b];
            dst.blocks[b] = .{
                .conv_w = cb.conv_weight.gpu_addr,
                .conv_b = cb.conv_bias.gpu_addr,
                .norm_w = cb.norm_weight.gpu_addr,
                .fc1_w = cb.fc1_weight.gpu_addr,
                .fc1_b = cb.fc1_bias.gpu_addr,
                .fc2_w = cb.fc2_weight.gpu_addr,
                .fc2_b = cb.fc2_bias.gpu_addr,
            };
        }
    }
    return out;
}

// ============================================================================
// Distributed Top-K Merge & Exact Sampling (528 B/token RDMA exchange)
// ============================================================================

pub fn mergeAndSampleToken(
    local: *const kernels_mod.LocalTopKOutput,
    peer: *const kernels_mod.LocalTopKOutput,
    params: SamplingParams,
    rng: *SplitMix64,
) u32 {
    // Combine up to 128 top candidates from both ranks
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
    tiger.assertAlways(n > 0, "mergeAndSampleToken requires >= 1 candidate");

    // Sort descending by logit, tie-break by lower global token_id (exact determinism)
    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    // Greedy fast path: 100% mathematically exact argmax across full 202,048 vocab
    if (params.temperature <= 0.0) {
        return merged[0].token_id;
    }

    const limit: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), n) else n;
    const inv_temp: f64 = 1.0 / @as(f64, params.temperature);
    const max_l: f64 = @as(f64, merged[0].logit);

    var probs: [128]f64 = undefined;
    var sum_p: f64 = 0.0;
    for (0..limit) |i| {
        const p = @exp((@as(f64, merged[i].logit) - max_l) * inv_temp);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
        return merged[0].token_id;
    }

    // Apply top_p nucleus cutoff
    var cutoff: usize = limit;
    if (params.top_p < 1.0 and params.top_p > 0.0) {
        const thresh = @as(f64, params.top_p) * sum_p;
        var cum: f64 = 0.0;
        cutoff = 1;
        for (0..limit) |i| {
            cum += probs[i];
            cutoff = i + 1;
            if (cum >= thresh) break;
        }
        // Renormalize over truncated nucleus
        sum_p = cum;
    }

    const r = rng.nextF64() * sum_p;
    var acc: f64 = 0.0;
    for (0..cutoff) |i| {
        acc += probs[i];
        if (r < acc) return merged[i].token_id;
    }
    return merged[cutoff - 1].token_id;
}

// ============================================================================
// Multimodal Prompt Expansion & Embedding Splicing Helpers (Rank 0)
// ============================================================================

const EncodedAttachments = struct {
    expanded_tokens: []u32,
    image_feats: []mm_mod.EncodedMedia,
    video_feats: []mm_mod.EncodedVideo,
    audio_feats: []mm_mod.EncodedMedia,

    fn deinit(self: *EncodedAttachments, ctx: *metal.Context, allocator: Allocator) void {
        allocator.free(self.expanded_tokens);
        for (self.image_feats) |m| m.deinit(ctx);
        allocator.free(self.image_feats);
        for (self.video_feats) |v| v.deinit(ctx, allocator);
        allocator.free(self.video_feats);
        for (self.audio_feats) |a| a.deinit(ctx);
        allocator.free(self.audio_feats);
    }
};

fn expandPlaceholder(
    allocator: Allocator,
    src: []const u8,
    marker: []const u8,
    replacements: []const []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var cursor: usize = 0;
    var rep_idx: usize = 0;
    while (std.mem.indexOfPos(u8, src, cursor, marker)) |pos| {
        if (rep_idx >= replacements.len) return error.ModalityPlaceholderMismatch;
        try out.appendSlice(allocator, src[cursor..pos]);
        try out.appendSlice(allocator, replacements[rep_idx]);
        rep_idx += 1;
        cursor = pos + marker.len;
    }
    if (rep_idx != replacements.len) return error.ModalityPlaceholderMismatch;
    try out.appendSlice(allocator, src[cursor..]);
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Phase 6B-1 Lever P6-L9: Paged Global KV Manager (RadixCache + SWA-2048 Slot State)
// ============================================================================

/// Computes deterministic SHA-256 `AttachmentDigest`s anchoring each multimodal attachment
/// to its exact expanded token span in `expanded_tokens` so repeated multimodal prefixes hit
/// in `RadixCache` while distinct attachments with identical placeholder tokens never collide.
pub fn computeAttachmentDigests(
    allocator: Allocator,
    expanded_tokens: []const u32,
    attachments: []const ct.MediaAttachment,
    image_tok_counts: []const usize,
    video_tok_counts: []const usize,
    audio_tok_counts: []const usize,
) ![]radix_mod.AttachmentDigest {
    if (attachments.len == 0) return &.{};

    var out: std.ArrayList(radix_mod.AttachmentDigest) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, attachments.len);

    var img_scan: usize = 0;
    var vid_scan: usize = 0;
    var aud_scan: usize = 0;
    var img_i: usize = 0;
    var vid_i: usize = 0;
    var aud_i: usize = 0;

    for (attachments) |att| {
        const target_tid: u32 = switch (att.kind) {
            .image => constants.IMAGE_TOKEN_ID,
            .video => constants.VIDEO_TOKEN_ID,
            .audio => constants.AUDIO_TOKEN_ID,
        };
        const r_kind: radix_mod.MediaKind = switch (att.kind) {
            .image => .image,
            .video => .video,
            .audio => .audio,
        };
        const scan_ptr: *usize = switch (att.kind) {
            .image => &img_scan,
            .video => &vid_scan,
            .audio => &aud_scan,
        };
        const want_toks: usize = switch (att.kind) {
            .image => blk: {
                const c = if (img_i < image_tok_counts.len) image_tok_counts[img_i] else 0;
                img_i += 1;
                break :blk c;
            },
            .video => blk: {
                const c = if (vid_i < video_tok_counts.len) video_tok_counts[vid_i] else 0;
                vid_i += 1;
                break :blk c;
            },
            .audio => blk: {
                const c = if (aud_i < audio_tok_counts.len) audio_tok_counts[aud_i] else 0;
                aud_i += 1;
                break :blk c;
            },
        };

        var start_pos: usize = expanded_tokens.len;
        var end_pos: usize = 0;
        var found: usize = 0;
        var p = scan_ptr.*;
        while (p < expanded_tokens.len and (want_toks == 0 or found < want_toks)) : (p += 1) {
            if (expanded_tokens[p] == target_tid) {
                if (found == 0) start_pos = p;
                end_pos = p + 1;
                found += 1;
            }
        }
        scan_ptr.* = p;
        const tok_off = if (found > 0) start_pos else 0;
        const tok_len = if (found > 0) (end_pos - start_pos) else 0;
        try out.append(allocator, radix_mod.AttachmentDigest.compute(.{
            .kind = r_kind,
            .payload = att.url,
            .token_offset = tok_off,
            .token_len = tok_len,
            .format = att.format,
            .detail = att.detail,
        }));
    }
    return out.toOwnedSlice(allocator);
}

pub const SlotKvState = struct {
    /// Active pinned physical global-KV page IDs for this slot (`0..pages.items.len - 1`).
    pages: std.ArrayList(u32) = .empty,
    /// Full token history whose SWA-2048 tail resides in this slot's private SWA ring.
    tokens: std.ArrayList(u32) = .empty,
    /// Multimodal digests associated with `tokens` (for exact SWA + global prefix verification).
    media_digests: std.ArrayList(radix_mod.AttachmentDigest) = .empty,
    /// Exact committed KV length currently valid in this slot's SWA ring.
    kv_len: usize = 0,
    /// Smallest token position whose SWA ring slot `pos % swa_capacity` has NOT been overwritten
    /// by any subsequent write (including ring wraps and speculative overshoots).
    swa_valid_start: usize = 0,
    /// True iff `pages` are currently pinned in `RadixCache`.
    pinned: bool = false,
    /// True iff a live request currently owns this slot (used by P6-L10a scheduler & single-batch).
    in_use: bool = false,
    /// Logical LRU clock for choosing a victim SWA slot on cold requests.
    last_used_tick: u64 = 0,

    pub fn deinit(self: *SlotKvState, allocator: Allocator) void {
        self.pages.deinit(allocator);
        self.tokens.deinit(allocator);
        self.media_digests.deinit(allocator);
    }

    pub fn clearSwaMetadata(self: *SlotKvState) void {
        self.tokens.clearRetainingCapacity();
        self.media_digests.clearRetainingCapacity();
        self.kv_len = 0;
        self.swa_valid_start = 0;
    }

    pub fn recordWriteEnd(self: *SlotKvState, end_pos: usize, swa_capacity: usize) void {
        if (end_pos > swa_capacity) {
            self.swa_valid_start = @max(self.swa_valid_start, end_pos - swa_capacity);
        }
    }
};

pub const MAX_DRAFT_RESTORE_PAGES: usize = spec_mod.DRAFT_SWA_WINDOW / radix_mod.PAGE_TOKENS;

pub const PrepareSlotResult = struct {
    /// Number of 64-token-aligned prefix tokens matched & ready to skip (`matched_blocks * 64`).
    prefix_hit: usize,
    /// If non-null and != target `slot_id`, caller must copy SWA-2048 rings from `swa_copy_from.? -> slot_id`.
    swa_copy_from: ?u32,
    /// True iff `prefix_hit > 0` AND the active neural drafter's SWA KV ring was verified intact
    /// so caller may set `sp.ctx_len = prefix_hit` instead of calling `sp.resetKv()`.
    draft_reused: bool = false,
    /// Phase 7 Lever P7-L7: pinned RadixDraftCache restore plan when `draft_restore_count > 0`.
    /// Caller MUST restore pages into `slot_id`'s draft ring and call `draft_cache.unpinPages(...)`!
    draft_restore_start_tok: usize = 0,
    draft_restore_end_tok: usize = 0,
    draft_restore_count: usize = 0,
    draft_restore_pages: [MAX_DRAFT_RESTORE_PAGES]u32 = @splat(0),
};

pub const PagedKvManager = struct {
    allocator: Allocator,
    radix: radix_mod.RadixCache,
    num_slots: usize,
    max_pages_per_seq: usize,
    swa_capacity: usize,
    swa_slack: usize,
    slots: [MAX_BATCH_SLOTS]SlotKvState = @splat(.{}),
    tick: u64 = 0,

    pub fn init(
        allocator: Allocator,
        num_pages: u32,
        num_slots: usize,
        max_pages_per_seq: usize,
        swa_capacity: usize,
    ) !PagedKvManager {
        tiger.assertAlways(num_slots >= 1 and num_slots <= MAX_BATCH_SLOTS, "PagedKvManager num_slots in 1..4");
        tiger.assertAlways(swa_capacity >= constants.SLIDING_WINDOW, "swa_capacity >= SLIDING_WINDOW");
        return .{
            .allocator = allocator,
            .radix = try radix_mod.RadixCache.init(allocator, num_pages),
            .num_slots = num_slots,
            .max_pages_per_seq = max_pages_per_seq,
            .swa_capacity = swa_capacity,
            .swa_slack = swa_capacity - constants.SLIDING_WINDOW,
        };
    }

    pub fn deinit(self: *PagedKvManager) void {
        for (0..MAX_BATCH_SLOTS) |s| {
            self.releaseSlotPins(@intCast(s));
            self.slots[s].deinit(self.allocator);
        }
        self.radix.deinit();
    }

    pub fn resetAll(self: *PagedKvManager) void {
        for (0..MAX_BATCH_SLOTS) |s| {
            self.slots[s].pages.clearRetainingCapacity();
            self.slots[s].clearSwaMetadata();
            self.slots[s].pinned = false;
            self.slots[s].in_use = false;
            self.slots[s].last_used_tick = 0;
        }
        self.radix.reset();
        self.tick = 0;
    }

    /// Unpins any active pages held by `slot_id` without discarding its SWA ring metadata.
    pub fn releaseSlotPins(self: *PagedKvManager, slot_id: u32) void {
        const slot = &self.slots[slot_id];
        if (slot.pinned and slot.pages.items.len > 0) {
            self.radix.unpinPages(slot.pages.items);
        }
        slot.pages.clearRetainingCapacity();
        slot.pinned = false;
    }

    /// Unpins pages AND discards SWA metadata + marks slot idle (used on error/abort so no
    /// sibling slot can ever copy a partially overwritten or aborted SWA ring).
    pub fn invalidateSlot(self: *PagedKvManager, slot_id: u32) void {
        self.releaseSlotPins(slot_id);
        self.slots[slot_id].clearSwaMetadata();
        self.slots[slot_id].in_use = false;
    }

    /// Records that GPU kernels are about to write KV positions up to `end_pos` in `slot_id`'s
    /// SWA ring, monotonically advancing `swa_valid_start` on any wrap-around (including spec overshoots).
    pub fn recordSlotWriteEnd(self: *PagedKvManager, slot_id: u32, end_pos: usize) void {
        if (slot_id < self.num_slots) {
            self.slots[slot_id].recordWriteEnd(end_pos, self.swa_capacity);
        }
    }

    fn isCandSwaIntact(self: *const PagedKvManager, cand: *const SlotKvState, hit_toks: usize) bool {
        if (cand.kv_len < hit_toks) return false;
        if (cand.kv_len - hit_toks > self.swa_slack) return false;
        const win_start: usize = if (hit_toks > constants.SLIDING_WINDOW)
            (hit_toks - constants.SLIDING_WINDOW)
        else
            0;
        return cand.swa_valid_start <= win_start;
    }

    /// Picks the best currently idle slot (`0..limit-1`) for a new request:
    /// 1. Prefers an idle slot whose own SWA-2048 ring already has the longest intact prefix match
    ///    (zero SWA memcpy and preserving warm draft ownership on ties!).
    /// 2. On cold miss, evicts the least-recently-used idle slot (preferring empty slots first),
    ///    preserving warm SWA banks for alternating multi-session conversations.
    pub fn selectBestFreeSlot(
        self: *const PagedKvManager,
        prompt_tokens: []const u32,
        media_digests: []const radix_mod.AttachmentDigest,
        slot_limit: usize,
        prefer_slot: ?u32,
    ) ?u32 {
        const limit = @min(slot_limit, self.num_slots);
        var best_match_slot: ?u32 = null;
        var best_match_blocks: usize = 0;

        var lru_slot: ?u32 = null;
        var lru_tick: u64 = std.math.maxInt(u64);

        const max_blocks = @min(prompt_tokens.len / radix_mod.PAGE_TOKENS, self.max_pages_per_seq);
        const usable_blocks = if (max_blocks > 0 and max_blocks * radix_mod.PAGE_TOKENS >= prompt_tokens.len)
            max_blocks - 1
        else
            max_blocks;

        for (0..limit) |s_idx| {
            const cand = &self.slots[s_idx];
            if (cand.in_use) continue;
            const s_u32: u32 = @intCast(s_idx);

            // Track LRU idle slot (empty slots with kv_len==0 & tick==0 naturally win first)
            if (lru_slot == null or cand.last_used_tick < lru_tick) {
                lru_slot = s_u32;
                lru_tick = cand.last_used_tick;
            }

            if (usable_blocks == 0 or cand.kv_len < radix_mod.PAGE_TOKENS or cand.tokens.items.len < radix_mod.PAGE_TOKENS) {
                continue;
            }
            const cand_full_blocks = @min(cand.kv_len, cand.tokens.items.len) / radix_mod.PAGE_TOKENS;
            const limit_blocks = @min(usable_blocks, cand_full_blocks);
            var common_blocks: usize = 0;
            while (common_blocks < limit_blocks) : (common_blocks += 1) {
                const start = common_blocks * radix_mod.PAGE_TOKENS;
                const end = start + radix_mod.PAGE_TOKENS;
                if (!std.mem.eql(u32, cand.tokens.items[start..end], prompt_tokens[start..end])) break;
                const mk_a = radix_mod.MediaPrefixKey.forBlock(cand.media_digests.items, start, radix_mod.PAGE_TOKENS);
                const mk_b = radix_mod.MediaPrefixKey.forBlock(media_digests, start, radix_mod.PAGE_TOKENS);
                if (!mk_a.eql(mk_b)) break;
            }
            if (common_blocks == 0) continue;
            // Only reuse `cand` directly if this request continues or matches `cand`'s entire
            // cached prefix (not a divergent session that merely shares a system prompt!).
            // Divergent sessions allocate an empty/LRU slot and still inherit the shared
            // prefix via `prepareSlot`'s fast `swa_copy_from` without thrashing sibling sessions.
            if (common_blocks < cand_full_blocks and common_blocks < usable_blocks) continue;
            if (!self.isCandSwaIntact(cand, common_blocks * radix_mod.PAGE_TOKENS)) continue;

            const is_preferred = (prefer_slot != null and prefer_slot.? == s_u32);
            if (common_blocks > best_match_blocks or
                (common_blocks == best_match_blocks and is_preferred))
            {
                best_match_blocks = common_blocks;
                best_match_slot = s_u32;
            }
        }

        return best_match_slot orelse lru_slot;
    }

    /// Matches the longest 64-tok-aligned prefix in `RadixCache` that ALSO has an intact
    /// SWA-2048 ring in some slot (`0..num_slots-1`). Pins matched global pages into `slot_id`,
    /// writes them into `page_table_row[0..hit_blocks]`, immediately updates `slot_id`'s SWA
    /// metadata so concurrent slots cannot observe stale pre-request state, and returns
    /// `prefix_hit`, optional `swa_copy_from`, and whether the neural drafter's SWA KV is reusable.
    pub fn prepareSlot(
        self: *PagedKvManager,
        slot_id: u32,
        prompt_tokens: []const u32,
        media_digests: []const radix_mod.AttachmentDigest,
        page_table_row: []u32,
        neural_spec_active: bool,
        draft_owner_match: bool,
        draft_spec_opt: ?*const spec_mod.Speculator,
    ) !PrepareSlotResult {
        return self.prepareSlotWithDraftCache(
            slot_id,
            prompt_tokens,
            media_digests,
            page_table_row,
            neural_spec_active,
            draft_owner_match,
            draft_spec_opt,
            null,
        );
    }

    pub fn prepareSlotWithDraftCache(
        self: *PagedKvManager,
        slot_id: u32,
        prompt_tokens: []const u32,
        media_digests: []const radix_mod.AttachmentDigest,
        page_table_row: []u32,
        neural_spec_active: bool,
        draft_owner_match: bool,
        draft_spec_opt: ?*const spec_mod.Speculator,
        draft_cache_opt: ?*radix_draft_mod.RadixDraftCache,
    ) !PrepareSlotResult {
        tiger.assertAlways(slot_id < self.num_slots, "prepareSlot slot_id OOB");
        self.releaseSlotPins(slot_id);
        self.tick += 1;
        const slot = &self.slots[slot_id];
        slot.last_used_tick = self.tick;

        const max_blocks = @min(prompt_tokens.len / radix_mod.PAGE_TOKENS, self.max_pages_per_seq);
        if (max_blocks == 0 or prompt_tokens.len <= radix_mod.PAGE_TOKENS) {
            slot.clearSwaMetadata();
            return .{ .prefix_hit = 0, .swa_copy_from = null, .draft_reused = false };
        }

        const tmp_pages = try self.allocator.alloc(u32, max_blocks);
        defer self.allocator.free(tmp_pages);

        const mr = self.radix.matchPrefix(prompt_tokens, media_digests, tmp_pages);
        var matched_blocks = mr.pages.len;
        // Always leave at least 1 uncached token so prefill computes logits!
        if (matched_blocks * radix_mod.PAGE_TOKENS >= prompt_tokens.len and matched_blocks > 0) {
            matched_blocks -= 1;
        }
        if (matched_blocks == 0) {
            slot.clearSwaMetadata();
            return .{ .prefix_hit = 0, .swa_copy_from = null, .draft_reused = false };
        }

        const draft_tail_start: usize = if (prompt_tokens.len > spec_mod.DRAFT_SWA_WINDOW)
            prompt_tokens.len - spec_mod.DRAFT_SWA_WINDOW
        else
            0;
        const max_cold_draft_blocks: usize = draft_tail_start / radix_mod.PAGE_TOKENS;

        var best_blocks: usize = 0;
        var best_swa_slot: ?u32 = null;
        var best_draft_reused: bool = false;
        var best_restore_start: usize = 0;
        var best_restore_end: usize = 0;
        var best_restore_count: usize = 0;
        var best_restore_pages: [MAX_DRAFT_RESTORE_PAGES]u32 = @splat(0);
        errdefer if (best_restore_count > 0) {
            if (draft_cache_opt) |dc| dc.unpinPages(best_restore_pages[0..best_restore_count]);
        };

        for (0..self.num_slots) |s_idx| {
            const s_u32: u32 = @intCast(s_idx);
            const cand = &self.slots[s_idx];
            if (cand.kv_len < radix_mod.PAGE_TOKENS or cand.tokens.items.len < radix_mod.PAGE_TOKENS) continue;

            // Find longest matching 64-tok block prefix between `cand` and `prompt_tokens` up to `matched_blocks`
            const limit_blocks = @min(matched_blocks, @min(cand.kv_len, cand.tokens.items.len) / radix_mod.PAGE_TOKENS);
            var common_blocks: usize = 0;
            while (common_blocks < limit_blocks) : (common_blocks += 1) {
                const start = common_blocks * radix_mod.PAGE_TOKENS;
                const end = start + radix_mod.PAGE_TOKENS;
                if (!std.mem.eql(u32, cand.tokens.items[start..end], prompt_tokens[start..end])) break;
                const mk_a = radix_mod.MediaPrefixKey.forBlock(cand.media_digests.items, start, radix_mod.PAGE_TOKENS);
                const mk_b = radix_mod.MediaPrefixKey.forBlock(media_digests, start, radix_mod.PAGE_TOKENS);
                if (!mk_a.eql(mk_b)) break;
            }
            if (common_blocks == 0) continue;

            var cand_blocks = common_blocks;
            var cand_draft_reused = false;
            var cand_restore_start: usize = 0;
            var cand_restore_end: usize = 0;
            var cand_restore_count: usize = 0;
            var cand_restore_pages: [MAX_DRAFT_RESTORE_PAGES]u32 = @splat(0);

            if (neural_spec_active) {
                const can_reuse_draft = draft_owner_match and s_u32 == slot_id and
                    (if (draft_spec_opt) |sp| sp.isSlotPrefixIntact(slot_id, common_blocks * radix_mod.PAGE_TOKENS, prompt_tokens.len) else false);
                if (can_reuse_draft) {
                    cand_draft_reused = true;
                } else {
                    var restored = false;
                    if (draft_cache_opt) |dc| {
                        const dflash_ok = if (draft_spec_opt) |sp| (sp.mode == .dflash2 and sp.num_draft_pool_pages > 0) else false;
                        if (dflash_ok) {
                            const plan = dc.lookupRestorePlan(
                                tmp_pages[0..common_blocks],
                                common_blocks * radix_mod.PAGE_TOKENS,
                                spec_mod.DRAFT_SWA_WINDOW,
                                &cand_restore_pages,
                            );
                            if (plan.ok) {
                                const plan_blocks = plan.end_tok / radix_mod.PAGE_TOKENS;
                                if (plan_blocks > max_cold_draft_blocks) {
                                    cand_blocks = plan_blocks;
                                    cand_restore_start = plan.start_tok;
                                    cand_restore_end = plan.end_tok;
                                    cand_restore_count = plan.num_blocks;
                                    restored = true;
                                } else {
                                    dc.unpinPages(plan.draft_pages);
                                }
                            }
                        }
                    }
                    if (!restored) {
                        // Draft KV is not reusable for this slot/prefix: cap target KV hit to
                        // `draft_tail_start` so prefill captures full target taps over the entire
                        // trailing 2048-tok draft window after resetting draft KV.
                        cand_blocks = @min(cand_blocks, max_cold_draft_blocks);
                        if (cand_blocks == 0) continue;
                    }
                }
            }

            const hit_toks = cand_blocks * radix_mod.PAGE_TOKENS;
            if (!self.isCandSwaIntact(cand, hit_toks)) {
                if (cand_restore_count > 0) {
                    if (draft_cache_opt) |dc| dc.unpinPages(cand_restore_pages[0..cand_restore_count]);
                }
                continue;
            }

            // Prefer more matched blocks; break ties in favor of in-place reusable draft KV, then zero SWA memcpy (`s_u32 == slot_id`).
            const better = (cand_blocks > best_blocks) or
                (cand_blocks == best_blocks and cand_draft_reused and !best_draft_reused) or
                (cand_blocks == best_blocks and cand_draft_reused == best_draft_reused and s_u32 == slot_id);
            if (better) {
                if (best_restore_count > 0) {
                    if (draft_cache_opt) |dc| dc.unpinPages(best_restore_pages[0..best_restore_count]);
                }
                best_blocks = cand_blocks;
                best_swa_slot = s_u32;
                best_draft_reused = cand_draft_reused;
                best_restore_start = cand_restore_start;
                best_restore_end = cand_restore_end;
                best_restore_count = cand_restore_count;
                best_restore_pages = cand_restore_pages;
            } else if (cand_restore_count > 0) {
                if (draft_cache_opt) |dc| dc.unpinPages(cand_restore_pages[0..cand_restore_count]);
            }
        }

        if (best_blocks == 0) {
            slot.clearSwaMetadata();
            return .{ .prefix_hit = 0, .swa_copy_from = null, .draft_reused = false };
        }

        const hit_toks = best_blocks * radix_mod.PAGE_TOKENS;
        const src_slot = best_swa_slot.?;
        const src_valid_start = self.slots[src_slot].swa_valid_start;

        // Immediately sync `slot`'s SWA metadata to the matched prefix (and preserve `src_valid_start`)
        // before pinning so no concurrent slot can ever observe pre-request stale metadata!
        slot.tokens.clearRetainingCapacity();
        try slot.tokens.appendSlice(self.allocator, prompt_tokens[0..hit_toks]);
        slot.media_digests.clearRetainingCapacity();
        try slot.media_digests.appendSlice(self.allocator, media_digests);
        slot.kv_len = hit_toks;
        slot.swa_valid_start = src_valid_start;

        const matched_slice = tmp_pages[0..best_blocks];
        self.radix.pinPages(matched_slice);
        errdefer self.radix.unpinPages(matched_slice);
        try slot.pages.appendSlice(self.allocator, matched_slice);
        slot.pinned = true;
        @memcpy(page_table_row[0..best_blocks], matched_slice);

        const copy_from: ?u32 = if (src_slot != slot_id) src_slot else null;
        return .{
            .prefix_hit = hit_toks,
            .swa_copy_from = copy_from,
            .draft_reused = best_draft_reused,
            .draft_restore_start_tok = best_restore_start,
            .draft_restore_end_tok = best_restore_end,
            .draft_restore_count = best_restore_count,
            .draft_restore_pages = best_restore_pages,
        };
    }

    /// Ensures `slot_id` owns pinned physical pages covering `[0 .. end_pos)`.
    /// Writes newly allocated page IDs into `page_table_row` and returns the start index of
    /// newly added pages (`old_len`) so the caller can sync only `[old_len .. new_len)` to Rank 1.
    pub fn ensurePages(
        self: *PagedKvManager,
        slot_id: u32,
        end_pos: usize,
        page_table_row: []u32,
    ) !usize {
        return self.ensurePagesWithDraftCache(slot_id, end_pos, page_table_row, null);
    }

    pub fn ensurePagesWithDraftCache(
        self: *PagedKvManager,
        slot_id: u32,
        end_pos: usize,
        page_table_row: []u32,
        draft_cache_opt: ?*radix_draft_mod.RadixDraftCache,
    ) !usize {
        tiger.assertAlways(slot_id < self.num_slots, "ensurePages slot_id OOB");
        const slot = &self.slots[slot_id];
        const need_pages = (end_pos + radix_mod.PAGE_TOKENS - 1) / radix_mod.PAGE_TOKENS;
        tiger.assertAlways(need_pages <= self.max_pages_per_seq, "ensurePages exceeds max_pages_per_seq");
        const old_len = slot.pages.items.len;
        while (slot.pages.items.len < need_pages) {
            const pid = try self.radix.allocPage();
            errdefer self.radix.unpinPage(pid);
            if (draft_cache_opt) |dc| dc.invalidateTargetPage(pid);
            const idx = slot.pages.items.len;
            try slot.pages.append(self.allocator, pid);
            slot.pinned = true;
            page_table_row[idx] = pid;
        }
        return old_len;
    }

    /// Zero-copy commits all completed 64-token blocks of `verified_tokens` into `RadixCache`
    /// while keeping `slot_id`'s active pins intact. Deduplicates any page that another concurrent
    /// slot already inserted and updates `page_table_row` (returns true if any entry changed).
    pub fn commitBlocks(
        self: *PagedKvManager,
        slot_id: u32,
        verified_tokens: []const u32,
        media_digests: []const radix_mod.AttachmentDigest,
        page_table_row: []u32,
    ) !bool {
        tiger.assertAlways(slot_id < self.num_slots, "commitBlocks slot_id OOB");
        const slot = &self.slots[slot_id];
        const full_blocks = @min(verified_tokens.len / radix_mod.PAGE_TOKENS, slot.pages.items.len);
        if (full_blocks == 0) return false;

        const resolved = try self.allocator.alloc(u32, full_blocks);
        defer self.allocator.free(resolved);

        _ = try self.radix.insertPrefixWithPages(
            verified_tokens[0 .. full_blocks * radix_mod.PAGE_TOKENS],
            media_digests,
            slot.pages.items[0..full_blocks],
            resolved,
        );

        var any_changed = false;
        for (0..full_blocks) |b| {
            if (resolved[b] != slot.pages.items[b]) {
                self.radix.pinPage(resolved[b]);
                self.radix.unpinPage(slot.pages.items[b]);
                slot.pages.items[b] = resolved[b];
                page_table_row[b] = resolved[b];
                any_changed = true;
            }
        }
        return any_changed;
    }

    /// Snapshots `slot_id`'s SWA ring metadata (`verified_tokens`, `media_digests`, `kv_len`),
    /// commits all completed 64-tok blocks to `RadixCache`, and unpins `slot_id`'s active pages.
    pub fn finishSlot(
        self: *PagedKvManager,
        slot_id: u32,
        verified_tokens: []const u32,
        media_digests: []const radix_mod.AttachmentDigest,
        kv_len: usize,
        page_table_row: []u32,
    ) !void {
        _ = try self.commitBlocks(slot_id, verified_tokens, media_digests, page_table_row);

        const slot = &self.slots[slot_id];
        slot.tokens.clearRetainingCapacity();
        try slot.tokens.appendSlice(self.allocator, verified_tokens);
        slot.media_digests.clearRetainingCapacity();
        try slot.media_digests.appendSlice(self.allocator, media_digests);
        slot.kv_len = kv_len;
        slot.recordWriteEnd(kv_len, self.swa_capacity);

        self.releaseSlotPins(slot_id);
        slot.in_use = false;
    }
};

// ============================================================================
// Engine — Main Dual-Mac TP=2 Multimodal Runtime
// ============================================================================

pub const Engine = struct {
    allocator: Allocator,
    config: EngineConfig,
    ctx: metal.Context,
    rdma: ?rdma_mod.Rdma = null,
    zc_send: ?metal.Buffer = null,
    zc_send_1: ?metal.Buffer = null,
    zc_recv: ?metal.Buffer = null,

    weights: weights_mod.ModelWeights,
    kernels: kernels_mod.KernelSet,
    kv: KvCache,
    scratch: ScratchBuffers,
    layer_arg_bank: ?LayerArgBank = null, // Phase 6 Lever P6-L4: pre-bound per-layer static ArgTables
    multimodal: ?mm_mod.MultimodalEncoder = null,
    tokenizer: ?tok_mod.Tokenizer = null, // Rank 0 loads tokenizer.json
    spec: ?spec_mod.Speculator = null, // Phase 4 L5-L6 lossless speculative drafter
    spec_bypass: bool = false, // Temporarily disable spec (used by `--spec-verify`)

    // KV / prefix cache tracking
    kv_len: usize = 0,
    swa_valid_start: usize = 0, // Monotonic SWA ring watermark for non-paged --prefix-cache
    draft_owner_slot: ?u32 = null, // Active single-batch slot currently owning neural draft KV
    cached_tokens: std.ArrayList(u32) = .empty,
    cached_had_media: bool = false,
    paged_mgr: ?PagedKvManager = null, // Phase 6 Lever P6-L9/P6-L10a: Rank-0 paged RadixCache manager
    draft_cache: ?radix_draft_mod.RadixDraftCache = null, // Phase 7 Lever P7-L7: Rank-0 paged draft KV mirror
    media_cache: ?media_cache_mod.MediaFeatureCache = null, // Phase 7 Lever P7-L9: Rank-0 multimodal feature LRU cache

    // Target hidden-state tap hook (Phase 4 Lever L5: DFlash2 / DSpark)
    tap_layer_mask: u64 = 0,
    tap_callback_ctx: ?*anyopaque = null,
    tap_callback: ?*const fn (ctx: ?*anyopaque, layer: usize, h_f32: GpuSlice, B: usize) void = null,

    // Phase 4 per-segment profiling accumulators (zero overhead when config.profile == false)
    prof_prefill: ProfileBucket = .{},
    prof_decode: ProfileBucket = .{},

    pub fn init(allocator: Allocator, config: EngineConfig) !Engine {
        const t0 = nowNs();
        var ctx = try metal.Context.init(config.metallib_path);
        errdefer ctx.deinit();

        // Initialize dual-rail Thunderbolt 5 RDMA when world_size == 2
        var rdma_opt: ?rdma_mod.Rdma = null;
        var zc_send_opt: ?metal.Buffer = null;
        var zc_send_1_opt: ?metal.Buffer = null;
        var zc_recv_opt: ?metal.Buffer = null;
        if (config.world_size == 2) {
            var r = try rdma_mod.Rdma.initRails(
                @intCast(config.rank),
                @intCast(config.world_size),
                config.peer_ip,
                config.rdma_port,
                config.dev0,
                config.dev1,
                config.dev2,
                config.dev3,
            );
            errdefer r.deinit();

            const zs = try ctx.wrapNoCopy(r.sendBufPtr(), r.slotBytes());
            errdefer ctx.freeBuf(zs);
            const zs1 = try ctx.wrapNoCopy(r.sendBufSlotPtr(1), r.slotBytes());
            errdefer ctx.freeBuf(zs1);
            const zr = try ctx.wrapNoCopy(r.recvBufPtr(), r.slotBytes());
            errdefer ctx.freeBuf(zr);
            try ctx.commitResidency();

            rdma_opt = r;
            zc_send_opt = zs;
            zc_send_1_opt = zs1;
            zc_recv_opt = zr;
            if (config.verbose) {
                std.debug.print("[engine] rank={d} RDMA ready: rails={d}, slot={d} MiB (zero-copy dual-slot MTLBuffer OK)\n", .{
                    config.rank, r.numRails(), r.slotBytes() / (1024 * 1024),
                });
            }
        }
        errdefer {
            if (zc_recv_opt) |b| ctx.freeBuf(b);
            if (zc_send_1_opt) |b| ctx.freeBuf(b);
            if (zc_send_opt) |b| ctx.freeBuf(b);
            if (rdma_opt) |*r| r.deinit();
        }

        // Pin process & main thread to Apple Silicon USER_INTERACTIVE QoS BEFORE weight load
        // (prevents background/SSH E-core throttling on Rank 1 during load & serving).
        metal.setQosInteractive();
        // Compile/load all Metal 4.1 language pipelines BEFORE weight load so P11-L2 GPU
        // first-touch can stripe physical 16 KiB pages across both UltraFusion dies!
        var kernels = try kernels_mod.KernelSet.initWithOptions(&ctx, config.precise_norms);
        errdefer kernels.deinit();

        // Load model weights directly into unified-memory Metal slabs
        var weights = try weights_mod.load(allocator, &ctx, config.model_dir, .{
            .rank = config.rank,
            .world_size = config.world_size,
            .precision = config.precision,
            .load_multimodal = config.load_multimodal,
            .load_embed_tokens = true,
            .shard_expert_projs = false, // full pre/post stored; dynamic slicing in decode!
            .fused_moe_gate_up = config.fused_weights,
            .ep_moe = config.ep_moe and config.world_size == 2,
            .load_layer_limit = config.load_layer_limit,
            .num_threads = config.num_load_threads,
            .max_slab_bytes = config.max_slab_bytes,
            .first_touch_ctx = if (config.gpu_first_touch) @ptrCast(&kernels) else null,
            .first_touch_fn = if (config.gpu_first_touch) &firstTouchArenaCallback else null,
            .verbose = config.verbose,
        });
        errdefer weights.deinit(&ctx);

        // Allocate KV cache arena (46 SWA rings + 16 full NoPE caches; paged when --paged-kv or --max-batch > 1)
        // Phase 18 Lever P18-L1: prefill_v4 splits each chunk into two sequential B0 = chunk/2 halves,
        // so swa_cap only needs SLIDING_WINDOW + chunk/2 (saving 1.44 GiB across 4 slots at --chunk 8192!).
        const use_paged = config.usePagedKv();
        const v4_half_swa = config.prefill_v4 and config.world_size == 2 and config.precision != .fp8 and config.prefill_chunk >= 512;
        const eff_swa_chunk = if (v4_half_swa) @max((config.prefill_chunk + 1) / 2, 512) else config.prefill_chunk;
        const swa_cap = constants.SLIDING_WINDOW + @max(eff_swa_chunk, config.swa_extra_slots);
        var kv = try KvCache.init(&ctx, config.kv_mode, config.max_ctx, swa_cap, weights.num_loaded_layers, use_paged, config.max_batch);
        errdefer kv.deinit(&ctx);
        // NOTE: Do NOT eagerly gpu_first_touch `kv.arena`! KV pages are written exclusively by GPU
        // `write_kv_*` kernels (so GPU naturally first-touches pages on demand), whereas eagerly
        // faulting 18-34 GiB of empty 256K-512K KV slabs at startup wastes startup time and can
        // push total wired RAM past macOS `iogpu.dynamic_lwm=1` when large file caches are present.

        // Allocate reusable activation scratch arena (ephemeral buffers sized to eff_swa_chunk = chunk/2 in prefill_v4, saving -460 MiB at chunk=8192!)
        var scratch = try ScratchBuffers.initEx(&ctx, config.prefill_chunk, eff_swa_chunk, config.max_ctx, config.precision == .fp8, weights.ep_moe);
        errdefer scratch.deinit(&ctx);
        if (config.gpu_first_touch) {
            try firstTouchArena(&kernels, &ctx, &scratch.arena);
        }

        // Phase 6 Lever P6-L9: Rank-0 PagedKvManager (64-tok LRU RadixCache + SWA-2048 slot state)
        var paged_mgr_opt: ?PagedKvManager = null;
        if (config.rank == 0 and use_paged) {
            paged_mgr_opt = try PagedKvManager.init(
                allocator,
                kv.num_pages,
                kv.num_slots,
                kv.max_pages_per_seq,
                swa_cap,
            );
        }
        errdefer if (paged_mgr_opt) |*pm| pm.deinit();

        // Initialize Rank-0 multimodal encoder (50L Vision ViT + 4-stage Audio Pyramid)
        var mm_opt: ?mm_mod.MultimodalEncoder = null;
        if (config.rank == 0 and config.load_multimodal and (weights.vision != null or weights.audio != null)) {
            const vp = if (weights.vision) |*vw| buildVisionPtrs(vw) else null;
            const ap = if (weights.audio) |*aw| buildAudioPtrs(aw) else null;
            mm_opt = try mm_mod.MultimodalEncoder.init(&ctx, vp, ap);
            if (mm_opt) |*m| m.use_nax_v2 = config.mm_fast;
        }
        errdefer if (mm_opt) |*m| m.deinit();

        // Phase 7 Lever P7-L9: Rank-0 bounded host-memory multimodal feature LRU cache (512 MiB)
        var media_cache_opt: ?media_cache_mod.MediaFeatureCache = null;
        if (config.rank == 0 and config.mm_fast and mm_opt != null) {
            media_cache_opt = media_cache_mod.MediaFeatureCache.initDefault(allocator);
        }
        errdefer if (media_cache_opt) |*mc| mc.deinit();

        // Rank 0 loads tokenizer.json
        var tok_opt: ?tok_mod.Tokenizer = null;
        if (config.rank == 0) {
            const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{config.model_dir});
            defer allocator.free(tok_path);
            tok_opt = try tok_mod.Tokenizer.initFromFile(allocator, tok_path);
        }
        errdefer if (tok_opt) |*t| t.deinit();

        // Initialize optional lossless speculative drafter (DFlash2 / DSpark / PLD)
        var spec_opt: ?spec_mod.Speculator = null;
        var draft_cache_opt: ?radix_draft_mod.RadixDraftCache = null;
        if (config.spec_mode != .off) {
            const resolved_spec = if (config.spec_mode == .auto) spec_mod.Speculator.resolveAutoMode(config.draft_model_dir) else config.spec_mode;
            const use_draft_tp1 = config.draft_tp1 and (resolved_spec == .dflash2);
            const want_draft_slots: usize = if (config.radix_draft_cache or config.batched_spec) spec_mod.MAX_DRAFT_SLOTS else 1;
            const want_draft_pool: u32 = if (config.radix_draft_cache) radix_draft_mod.DEFAULT_MAX_DRAFT_PAGES else 0;

            if (use_draft_tp1) {
                if (config.rank == 0) {
                    spec_opt = try spec_mod.Speculator.initEx2(
                        allocator,
                        &ctx,
                        resolved_spec,
                        config.spec_pld,
                        config.draft_model_dir,
                        0,
                        1,
                        config.prefill_chunk,
                        config.draft_mode,
                        config.verbose,
                        config.fused_weights,
                        want_draft_slots,
                        want_draft_pool,
                        if (config.gpu_first_touch) &kernels else null,
                    );
                    if (spec_opt) |*s| {
                        s.use_small_nax = config.moe_decode_v2;
                        s.adaptive_k = config.adaptive_k;
                        s.use_lm_head_nax = config.lm_head_nax;
                        s.spec_tree_16 = config.spec_tree_16;
                        s.spec_tree_adaptive = config.spec_tree_adaptive;
                        s.batched_adaptive_k = config.batched_adaptive_k;
                        try s.initDraftLmNvfp4Tp1(
                            &ctx,
                            &weights,
                            if (rdma_opt) |*r| r else null,
                            config.world_size,
                            if (config.gpu_first_touch) &kernels else null,
                            config.verbose,
                        );
                        if (config.radix_draft_cache and s.mode == .dflash2 and s.num_draft_pool_pages > 0) {
                            draft_cache_opt = try radix_draft_mod.RadixDraftCache.init(allocator, s.num_draft_pool_pages);
                        }
                    }
                } else if (config.world_size == 2) {
                    // Rank 1 allocates 0 GiB for draft weights & sends its quantized lm_head half once over RDMA!
                    if (rdma_opt) |*r| {
                        try spec_mod.Speculator.sendRank1LmHeadNvfp4(allocator, &weights, r, config.verbose);
                    }
                }
            } else {
                spec_opt = try spec_mod.Speculator.initEx2(
                    allocator,
                    &ctx,
                    config.spec_mode,
                    config.spec_pld,
                    config.draft_model_dir,
                    config.rank,
                    config.world_size,
                    config.prefill_chunk,
                    config.draft_mode,
                    config.verbose,
                    config.fused_weights,
                    want_draft_slots,
                    want_draft_pool,
                    if (config.gpu_first_touch) &kernels else null,
                );
                if (spec_opt) |*s| {
                    s.use_small_nax = config.moe_decode_v2;
                    s.profile = config.profile;
                    s.adaptive_k = config.adaptive_k;
                    s.use_lm_head_nax = config.lm_head_nax;
                    s.spec_tree_16 = config.spec_tree_16;
                    s.spec_tree_adaptive = config.spec_tree_adaptive;
                    s.batched_adaptive_k = config.batched_adaptive_k;
                    if (config.draft_mode == .nvfp4) {
                        try s.initDraftLmNvfp4Local(&ctx, &weights, if (config.gpu_first_touch) &kernels else null, config.verbose);
                    } else if (config.draft_lm_fp8) {
                        try s.initDraftLmFp8(&ctx, &weights, config.verbose);
                    }
                    if (config.rank == 0 and config.radix_draft_cache and s.mode == .dflash2 and s.num_draft_pool_pages > 0) {
                        draft_cache_opt = try radix_draft_mod.RadixDraftCache.init(allocator, s.num_draft_pool_pages);
                    }
                }
            }
        }
        errdefer if (draft_cache_opt) |*dc| dc.deinit();
        errdefer if (spec_opt) |*s| s.deinit(&ctx);

        // Phase 6 Lever P6-L4: optional pre-allocated static per-layer MTL4ArgumentTable bank
        var bank_opt: ?LayerArgBank = null;
        if (config.static_argtables and !config.fused_weights and !weights.ep_moe) {
            bank_opt = try LayerArgBank.init(allocator, &ctx, &weights, &kv, &scratch, zc_send_opt);
        }
        errdefer if (bank_opt) |*b| b.deinit();

        // Synchronize both ranks after loading weights so cluster is ready together
        if (rdma_opt) |*r| {
            try r.barrier();
        }

        if (config.verbose) {
            const sec = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
            std.debug.print(
                "[engine] rank={d} READY in {d:.2}s | weights={d:.2} GiB | KV={d:.2} GiB (ctx={d}, {s}) | scratch={d:.1} MiB | spec={s}\n",
                .{
                    config.rank,
                    sec,
                    @as(f64, @floatFromInt(weights.arena.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(kv.totalBytes())) / (1024.0 * 1024.0 * 1024.0),
                    config.max_ctx,
                    @tagName(config.kv_mode),
                    @as(f64, @floatFromInt(scratch.arena.total_capacity)) / (1024.0 * 1024.0),
                    if (spec_opt) |*s| @tagName(s.mode) else "off",
                },
            );
        }

        return .{
            .allocator = allocator,
            .config = config,
            .ctx = ctx,
            .rdma = rdma_opt,
            .zc_send = zc_send_opt,
            .zc_send_1 = zc_send_1_opt,
            .zc_recv = zc_recv_opt,
            .weights = weights,
            .kernels = kernels,
            .kv = kv,
            .scratch = scratch,
            .layer_arg_bank = bank_opt,
            .multimodal = mm_opt,
            .tokenizer = tok_opt,
            .spec = spec_opt,
            .paged_mgr = paged_mgr_opt,
            .draft_cache = draft_cache_opt,
            .media_cache = media_cache_opt,
        };
    }

    pub fn deinit(self: *Engine) void {
        if (self.config.profile) {
            self.prof_prefill.print(self.config.rank, "prefill");
            self.prof_decode.print(self.config.rank, "decode");
            if (self.spec) |*s| s.printProfile();
        }
        if (self.media_cache) |*mc| mc.deinit();
        if (self.draft_cache) |*dc| dc.deinit();
        if (self.paged_mgr) |*pm| pm.deinit();
        self.cached_tokens.deinit(self.allocator);
        // Drain GPU and detach/end Metal 4 residency set BEFORE releasing any MTLBuffers
        // (eliminates IOKit `IOConnectUnmapMemory failed: kr=0xe00002c2` on RDMA wrapNoCopy exit!)
        self.ctx.releaseResidency();
        if (self.spec) |*s| s.deinit(&self.ctx);
        if (self.tokenizer) |*t| t.deinit();
        if (self.multimodal) |*m| m.deinit();
        if (self.layer_arg_bank) |*b| b.deinit();
        self.scratch.deinit(&self.ctx);
        self.kv.deinit(&self.ctx);
        self.kernels.deinit();
        self.weights.deinit(&self.ctx);
        if (self.zc_recv) |b| self.ctx.freeBuf(b);
        if (self.zc_send_1) |b| self.ctx.freeBuf(b);
        if (self.zc_send) |b| self.ctx.freeBuf(b);
        // Destroy Metal context (drains GPU, detaches residency set, removes & commits all allocations, ends residency)
        // strictly BEFORE freeing RDMA send/recv backing pages to prevent IOConnectUnmapMemory kr=0xe00002c2.
        self.ctx.deinit();
        if (self.rdma) |*r| r.deinit();
    }

    pub fn resetKvLocal(self: *Engine) void {
        self.kv_len = 0;
        self.swa_valid_start = 0;
        self.draft_owner_slot = null;
        self.cached_tokens.clearRetainingCapacity();
        self.cached_had_media = false;
        if (self.paged_mgr) |*pm| pm.resetAll();
        if (self.draft_cache) |*dc| dc.reset();
        if (self.spec) |*s| s.resetKv();
    }

    pub fn resetKvCluster(self: *Engine) !void {
        tiger.assertAlways(self.config.rank == 0, "resetKvCluster must be called on rank 0");
        self.resetKvLocal();
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @backingInt(CtrlOp.reset_kv) };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
        }
    }

    pub fn shutdownCluster(self: *Engine) void {
        if (self.config.rank == 0) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{ .op = @backingInt(CtrlOp.shutdown) };
                r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader)) catch {};
            }
        }
    }

    fn firstTouchArena(ks: *const kernels_mod.KernelSet, ctx: *metal.Context, arena: *const arena_mod.GpuArena) !void {
        if (arena.num_slabs == 0) return;
        try ctx.cmdBegin();
        try ctx.encBegin();
        for (0..arena.num_slabs) |si| {
            ks.dispatchFirstTouchPages(ctx, arena.slabs[si].base_gpu, arena.slabs[si].capacity);
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }

    fn firstTouchArenaCallback(raw_ctx: ?*const anyopaque, ctx: *metal.Context, arena: *const arena_mod.GpuArena) anyerror!void {
        const ks: *const kernels_mod.KernelSet = @ptrCast(@alignCast(raw_ctx orelse return));
        try firstTouchArena(ks, ctx, arena);
    }

    /// Phase 11 Lever P11-L5a: Zero-Cold-First-Request Pipeline Pre-Warm.
    /// Runs tiny dummy prefill (B=32), tree/linear speculative draft+verify, and B=1 decode passes
    /// in SPMD lockstep BEFORE `/health` reports ready, then cleanly resets all KV/cache/stats.
    /// Eliminates the one-time ~2.95 s Metal 4 PSO specialization stall paid by Request #1.
    pub fn warmupServePipelines(self: *Engine) !void {
        tiger.assertAlways(self.config.rank == 0, "warmupServePipelines must run on rank 0");
        const t0 = nowNs();
        var dummy_toks: [32]u32 = undefined;
        dummy_toks[0] = constants.BOS_TOKEN_ID;
        for (1..dummy_toks.len) |i| dummy_toks[i] = @intCast(100 + i);

        var peer_topks: [MAX_LOGITS_B]kernels_mod.LocalTopKOutput = undefined;
        const neural_active = self.hasActiveNeuralSpec();
        const tap_flag: u32 = if (neural_active) CtrlFlags.CAPTURE_TAPS else 0;

        // 1. Warm prefill pipelines (B=32, pos=0)
        try self.clusterForwardTokensForSlot(
            &dummy_toks,
            0,
            0,
            CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
            1,
            peer_topks[0..1],
        );

        // 2. Warm speculative draft + verify pipelines (tree or linear)
        if (neural_active) {
            try self.clusterDraftIngestForSlot(0, 0, dummy_toks.len, 0);
            var rng = SplitMix64.init(0x5741_524D_5550_0001);
            const k_warm: usize = @min(self.config.draft_k, spec_mod.MAX_DRAFT_TOKENS);
            if (k_warm >= 2 and self.useTreeSpec(0.6) and self.spec.?.mode == .dflash2) {
                const tree = try self.clusterDraftProposeTreeForSlot(0, dummy_toks[31], k_warm, 0.6, true, &rng);
                const B = tree.count;
                var tctx = TreeVerifyContext{};
                for (0..B) |i| {
                    tctx.tree_masks[i] = tree.ancestor_masks[i];
                    tctx.pos_deltas[i] = @intCast(tree.pos_deltas[i]);
                }
                try self.clusterForwardTreeVerifyForSlot(
                    tree.tokens[0..B],
                    dummy_toks.len,
                    0,
                    &tctx,
                    CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
                    peer_topks[0..B],
                );
            } else if (k_warm > 0) {
                const prop = try self.clusterDraftProposeForSlot(0, dummy_toks[31], k_warm, 0.6, &rng);
                var vtoks: [1 + spec_mod.MAX_DRAFT_TOKENS]u32 = undefined;
                vtoks[0] = dummy_toks[31];
                for (0..prop.count) |k| vtoks[1 + k] = prop.tokens[k];
                const B = 1 + prop.count;
                try self.clusterForwardTokensForSlot(
                    vtoks[0..B],
                    dummy_toks.len,
                    0,
                    CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
                    B,
                    peer_topks[0..B],
                );
            }
        }

        // 3. Warm B=1 decode pipelines
        const one_tok = [_]u32{dummy_toks[31]};
        try self.clusterForwardTokensForSlot(
            &one_tok,
            dummy_toks.len,
            0,
            CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK,
            1,
            peer_topks[0..1],
        );

        // 4. Cleanly reset all KV, caches, spec stats, and profile buckets
        try self.resetKvCluster();
        if (self.spec) |*sp| sp.stats = .{};
        self.prof_prefill.reset();
        self.prof_decode.reset();

        if (self.config.verbose) {
            const sec = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
            std.debug.print("[serve] rank=0 pipeline pre-warm complete in {d:.2}s\n", .{sec});
        }
    }

    // ========================================================================
    // Internal Linear / MoE Dispatch Helpers (Exact / FP8 / NVFP4 + NAX)
    // ========================================================================

    fn dispatchLinearStatic(
        self: *Engine,
        at: metal.ArgTable,
        w: *const weights_mod.LinearWeight,
        x_addr: u64,
        y_addr: u64,
        M: u32,
    ) void {
        const N: u32 = w.rows;
        const K: u32 = w.cols;
        const p_slot = LayerArgTables.linearParamSlot(w.format);
        switch (w.format) {
            .bf16 => {
                if (M == 1 and self.config.gemv_b1) {
                    const params = kernels_mod.GemvParams{ .M = 1, .N = N, .K = K };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemvParams, &params));
                    self.ctx.setPipeline(self.kernels.gemv_bf16_b1);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 15) / 16, 1, 1, 128, 1, 1);
                } else if (M >= self.config.nax_min_batch) {
                    const params = kernels_mod.GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemmNaxParams, &params));
                    if (self.config.nax_v2) {
                        self.ctx.setPipeline(self.kernels.gemm_bf16_nax_v2);
                        self.ctx.setArgTable(at);
                        self.ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.kernels.nax_simd_width * 4, 1, 1);
                    } else {
                        self.ctx.setPipeline(self.kernels.gemm_bf16_nax);
                        self.ctx.setArgTable(at);
                        self.ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, self.kernels.nax_simd_width * 4, 1, 1);
                    }
                } else if (self.config.moe_decode_v2 and M >= 4) {
                    const params = kernels_mod.GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemmNaxParams, &params));
                    self.ctx.setPipeline(self.kernels.gemm_bf16_nax_small);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 63) / 64, (M + 15) / 16, 1, self.kernels.nax_simd_width * 4, 1, 1);
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    const params = kernels_mod.GemvParams{ .M = M, .N = N, .K = K };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemvParams, &params));
                    self.ctx.setPipeline(self.kernels.gemv_bf16_mb);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                } else {
                    const params = kernels_mod.GemvParams{ .M = M, .N = N, .K = K };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemvParams, &params));
                    self.ctx.setPipeline(self.kernels.gemv_bf16);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                }
            },
            .fp8 => {
                if ((self.config.nax_v2 and M >= self.config.nax_min_batch and (@as(usize, M) * K * 2 <= self.scratch.half_act_buf.size)) or
                    (self.config.moe_decode_v2 and M >= 4 and M < self.config.nax_min_batch and (@as(usize, M) * K * 2 <= self.scratch.half_act_buf.size)))
                {
                    // Hardware FP8 NAX reads half_act_buf at slot 0; delegate to dynamic helper
                    self.dispatchLinear(w, x_addr, y_addr, M);
                    return;
                }
                const params = kernels_mod.GemvParams{ .M = M, .N = N, .K = K, .group_size = 0 };
                at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemvParams, &params));
                if (M == 1 and self.config.gemv_b1) {
                    self.ctx.setPipeline(self.kernels.gemv_fp8_b1);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 15) / 16, 1, 1, 128, 1, 1);
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    self.ctx.setPipeline(self.kernels.gemv_fp8_mb);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                } else {
                    self.ctx.setPipeline(self.kernels.gemv_fp8);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                }
            },
            .nvfp4 => {
                if (self.config.nax_v2 and M >= self.config.nax_min_batch) {
                    const params = kernels_mod.GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), ._pad = 0 };
                    at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemmNaxParams, &params));
                    self.ctx.setPipeline(self.kernels.gemm_nvfp4_nax);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.kernels.nax_simd_width * 4, 1, 1);
                    return;
                }
                const params = kernels_mod.GemvParams{ .M = M, .N = N, .K = K, .group_size = 0 };
                at.setAddr(p_slot, self.ctx.pushConstants(kernels_mod.GemvParams, &params));
                if (M == 1 and self.config.gemv_b1) {
                    self.ctx.setPipeline(self.kernels.gemv_nvfp4_b1);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, 1, 1, 128, 1, 1);
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    self.ctx.setPipeline(self.kernels.gemv_nvfp4_mb);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                } else {
                    self.ctx.setPipeline(self.kernels.gemv_nvfp4);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                }
            },
        }
    }

    fn dispatchLayerMoeStatic(
        self: *Engine,
        t: *const LayerArgTables,
        bank: *const LayerArgBank,
        lw: *const weights_mod.LayerWeights,
        B: usize,
        B_u32: u32,
        MH_u32: u32,
    ) void {
        const fmt = lw.experts.format;
        const gu_dec_pslot: u32 = switch (fmt) {
            .nvfp4 => 9,
            .bf16 => 5,
            .fp8 => 7,
        };
        const dn_dec_pslot: u32 = switch (fmt) {
            .nvfp4 => 6,
            .bf16 => 4,
            .fp8 => 5,
        };
        const gu_bat_pslot: u32 = gu_dec_pslot + 1;
        const dn_bat_pslot: u32 = dn_dec_pslot + 1;

        if (B >= self.config.effectiveMoePrefillMinBatch()) {
            var gu_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = LOCAL_MOE_INTER, .K = MH_u32 };
            var dn_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = MH_u32, .K = LOCAL_MOE_INTER };
            const tile_n: u32 = if (fmt == .fp8) 4 else 64;
            const tx: u32 = if (fmt == .fp8) 128 else self.kernels.nax_simd_width * 4;
            if (self.config.moe_compact_indirect) {
                const bp = kernels_mod.MoeBucketCompactParams{
                    .total_routes = B_u32 * @as(u32, constants.TOP_K),
                    .num_experts = @intCast(constants.NUM_EXPERTS),
                    .grid_x_gu = (gu_p.N + tile_n - 1) / tile_n,
                    .grid_x_dn = (dn_p.N + tile_n - 1) / tile_n,
                };
                bank.at_buckets_compact.setAddr(4, self.ctx.pushConstants(kernels_mod.MoeBucketCompactParams, &bp));
                self.ctx.setPipeline(self.kernels.moe_build_expert_buckets_compact);
                self.ctx.setArgTable(bank.at_buckets_compact);
                self.ctx.dispatchTg(1, 1, 1, 256, 1, 1);
                gu_p.group_size |= kernels_mod.MOE_COMPACT_FLAG;
                dn_p.group_size |= kernels_mod.MOE_COMPACT_FLAG;
            } else {
                const bp = kernels_mod.MoeBucketParams{
                    .total_routes = B_u32 * @as(u32, constants.TOP_K),
                    .num_experts = @intCast(constants.NUM_EXPERTS),
                };
                bank.at_buckets.setAddr(3, self.ctx.pushConstants(kernels_mod.MoeBucketParams, &bp));
                self.ctx.setPipeline(self.kernels.moe_build_expert_buckets);
                self.ctx.setArgTable(bank.at_buckets);
                self.ctx.dispatchTg(1, 1, 1, 256, 1, 1);
            }
            self.ctx.barrier();

            t.at_moe_gu_bat.setAddr(gu_bat_pslot, self.ctx.pushConstants(kernels_mod.MoePrefillParams, &gu_p));
            self.ctx.setPipeline(switch (fmt) {
                .nvfp4 => if (self.config.nax_v2) self.kernels.moe_prefill_gate_up_swiglu_nvfp4_v2 else self.kernels.moe_prefill_gate_up_swiglu_nvfp4,
                .bf16 => self.kernels.moe_prefill_gate_up_swiglu_bf16,
                .fp8 => self.kernels.moe_prefill_gate_up_swiglu_fp8,
            });
            self.ctx.setArgTable(t.at_moe_gu_bat);
            if (self.config.moe_compact_indirect) {
                self.ctx.dispatchTgIndirect(self.scratch.moe_indirect_args.gpu_addr, tx, 1, 1);
            } else {
                self.ctx.dispatchTg((gu_p.N + tile_n - 1) / tile_n, gu_p.num_experts, 1, tx, 1, 1);
            }
            self.ctx.barrier();

            t.at_moe_dn_bat.setAddr(dn_bat_pslot, self.ctx.pushConstants(kernels_mod.MoePrefillParams, &dn_p));
            self.ctx.setPipeline(switch (fmt) {
                .nvfp4 => self.kernels.moe_prefill_down_nvfp4,
                .bf16 => self.kernels.moe_prefill_down_bf16,
                .fp8 => self.kernels.moe_prefill_down_fp8,
            });
            self.ctx.setArgTable(t.at_moe_dn_bat);
            if (self.config.moe_compact_indirect) {
                self.ctx.dispatchTgIndirect(self.scratch.moe_indirect_args.gpu_addr + 16, tx, 1, 1);
            } else {
                self.ctx.dispatchTg((dn_p.N + tile_n - 1) / tile_n, dn_p.num_experts, 1, tx, 1, 1);
            }
        } else if (self.config.moe_verify_dedup and B >= 2 and fmt != .fp8) {
            var gu_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = LOCAL_MOE_INTER, .K = MH_u32 };
            var dn_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = MH_u32, .K = LOCAL_MOE_INTER };
            if (self.config.moe_compact_indirect) {
                const bp = kernels_mod.MoeBucketCompactParams{
                    .total_routes = B_u32 * @as(u32, constants.TOP_K),
                    .num_experts = @intCast(constants.NUM_EXPERTS),
                    .grid_x_gu = (gu_p.N + 3) / 4,
                    .grid_x_dn = (dn_p.N + 3) / 4,
                };
                bank.at_buckets_compact.setAddr(4, self.ctx.pushConstants(kernels_mod.MoeBucketCompactParams, &bp));
                self.ctx.setPipeline(self.kernels.moe_build_expert_buckets_compact);
                self.ctx.setArgTable(bank.at_buckets_compact);
                self.ctx.dispatchTg(1, 1, 1, 256, 1, 1);
                gu_p.group_size |= kernels_mod.MOE_COMPACT_FLAG;
                dn_p.group_size |= kernels_mod.MOE_COMPACT_FLAG;
            } else {
                const bp = kernels_mod.MoeBucketParams{
                    .total_routes = B_u32 * @as(u32, constants.TOP_K),
                    .num_experts = @intCast(constants.NUM_EXPERTS),
                };
                bank.at_buckets.setAddr(3, self.ctx.pushConstants(kernels_mod.MoeBucketParams, &bp));
                self.ctx.setPipeline(self.kernels.moe_build_expert_buckets);
                self.ctx.setArgTable(bank.at_buckets);
                self.ctx.dispatchTg(1, 1, 1, 256, 1, 1);
            }
            self.ctx.barrier();

            t.at_moe_gu_bat.setAddr(gu_bat_pslot, self.ctx.pushConstants(kernels_mod.MoePrefillParams, &gu_p));
            self.ctx.setPipeline(if (fmt == .nvfp4) self.kernels.moe_verify_gate_up_swiglu_nvfp4 else self.kernels.moe_verify_gate_up_swiglu_bf16);
            self.ctx.setArgTable(t.at_moe_gu_bat);
            if (self.config.moe_compact_indirect) {
                self.ctx.dispatchTgIndirect(self.scratch.moe_indirect_args.gpu_addr, 128, 1, 1);
            } else {
                self.ctx.dispatchTg((gu_p.N + 3) / 4, gu_p.num_experts, 1, 128, 1, 1);
            }
            self.ctx.barrier();

            t.at_moe_dn_bat.setAddr(dn_bat_pslot, self.ctx.pushConstants(kernels_mod.MoePrefillParams, &dn_p));
            self.ctx.setPipeline(if (fmt == .nvfp4) self.kernels.moe_verify_down_nvfp4 else self.kernels.moe_verify_down_bf16);
            self.ctx.setArgTable(t.at_moe_dn_bat);
            if (self.config.moe_compact_indirect) {
                self.ctx.dispatchTgIndirect(self.scratch.moe_indirect_args.gpu_addr + 16, 128, 1, 1);
            } else {
                self.ctx.dispatchTg((dn_p.N + 3) / 4, dn_p.num_experts, 1, 128, 1, 1);
            }
        } else {
            const gu_p = kernels_mod.MoeParams{ .M = B_u32, .N = LOCAL_MOE_INTER, .K = MH_u32, .top_k = constants.TOP_K };
            const dn_p = kernels_mod.MoeParams{ .M = B_u32, .N = MH_u32, .K = LOCAL_MOE_INTER, .top_k = constants.TOP_K };
            t.at_moe_gu_dec.setAddr(gu_dec_pslot, self.ctx.pushConstants(kernels_mod.MoeParams, &gu_p));
            self.ctx.setPipeline(switch (fmt) {
                .nvfp4 => if (self.config.moe_decode_v2) self.kernels.moe_gate_up_swiglu_nvfp4_v2 else self.kernels.moe_gate_up_swiglu_nvfp4,
                .bf16 => self.kernels.moe_gate_up_swiglu_bf16,
                .fp8 => self.kernels.moe_gate_up_swiglu_fp8,
            });
            self.ctx.setArgTable(t.at_moe_gu_dec);
            self.ctx.dispatchTg((LOCAL_MOE_INTER + 3) / 4, B_u32 * @as(u32, constants.TOP_K), 1, 128, 1, 1);
            self.ctx.barrier();

            t.at_moe_dn_dec.setAddr(dn_dec_pslot, self.ctx.pushConstants(kernels_mod.MoeParams, &dn_p));
            self.ctx.setPipeline(switch (fmt) {
                .nvfp4 => if (self.config.moe_decode_v2) self.kernels.moe_down_nvfp4_v2 else self.kernels.moe_down_nvfp4,
                .bf16 => self.kernels.moe_down_bf16,
                .fp8 => self.kernels.moe_down_fp8,
            });
            self.ctx.setArgTable(t.at_moe_dn_dec);
            self.ctx.dispatchTg((MH_u32 + 3) / 4, B_u32 * @as(u32, constants.TOP_K), 1, 128, 1, 1);
        }
    }

    fn dispatchLinear(
        self: *Engine,
        w: *const weights_mod.LinearWeight,
        x_addr: u64,
        y_addr: u64,
        M: u32,
    ) void {
        self.dispatchLinearSlice(w, 0, w.rows, x_addr, y_addr, M);
    }

    fn dispatchLinearSlice(
        self: *Engine,
        w: *const weights_mod.LinearWeight,
        row_start: u32,
        num_rows: u32,
        x_addr: u64,
        y_addr: u64,
        M: u32,
    ) void {
        const K: u32 = w.cols;
        switch (w.format) {
            .bf16 => {
                const w_off: u64 = @as(u64, row_start) * @as(u64, K) * 2;
                const w_addr = w.data.gpu_addr + w_off;
                if (M == 1 and self.config.qmv_fast) {
                    self.kernels.dispatchGemvBf16V3(&self.ctx, x_addr, w_addr, y_addr, num_rows, K);
                } else if (M == 1 and self.config.gemv_b1) {
                    self.kernels.dispatchGemvBf16B1(&self.ctx, x_addr, w_addr, y_addr, num_rows, K);
                } else if (self.config.moe_decode_v2 and M >= 2 and M <= 8) {
                    // Phase 12 Lever P12-L1: barrier-free scalar-hoisted 8R GEMV (best on 255 GiB cold DRAM!)
                    self.kernels.dispatchGemvBf16Mb(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                } else if (self.config.moe_decode_v2 and self.config.bf16_sk2 and M >= 9 and M <= 16 and num_rows <= LOCAL_QKVG_DIM and K >= 4096 and (K % 4 == 0)) {
                    // Phase 18+: Split-K=4 16x64 sg4 striped NAX across ALL 4 BF16 dense projections
                    self.kernels.dispatchGemmBf16Nax16x64Sk4(&self.ctx, x_addr, w_addr, self.scratch.sk2_partials.gpu_addr, y_addr, M, num_rows, K);
                } else if (self.config.moe_decode_v2 and M >= 9 and M <= 16) {
                    // Phase 12 Lever P12-L1: 16x32 sg2 striped NAX
                    self.kernels.dispatchGemmBf16Nax16x32(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                } else if (self.config.moe_decode_v2 and self.config.bf16_sk2 and M >= 17 and M <= 32 and num_rows <= LOCAL_QKVG_DIM and K >= 4096 and (K % 4 == 0)) {
                    // Phase 18+: Split-K=4 32x64 sg4 striped NAX across ALL 4 BF16 dense projections for c4
                    self.kernels.dispatchGemmBf16Nax32x64Sk4(&self.ctx, x_addr, w_addr, self.scratch.sk2_partials.gpu_addr, y_addr, M, num_rows, K);
                } else if (self.config.moe_decode_v2 and M >= 17 and M <= 63) {
                    // Phase 12 Lever P12-L1: 32x32 sg4 striped NAX
                    self.kernels.dispatchGemmBf16Nax32x32(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                } else if (M >= self.config.nax_min_batch) {
                    if (self.config.nax_v2) {
                        self.kernels.dispatchGemmBf16NaxV2(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                    } else {
                        self.kernels.dispatchGemmBf16Nax(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                    }
                } else if (self.config.moe_decode_v2 and M >= 4) {
                    self.kernels.dispatchGemmBf16NaxSmall(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    self.kernels.dispatchGemvBf16Mb(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                } else {
                    self.kernels.dispatchGemvBf16(&self.ctx, x_addr, w_addr, y_addr, M, num_rows, K);
                }
            },
            .fp8 => {
                const w_off: u64 = @as(u64, row_start) * @as(u64, K);
                const s_off: u64 = @as(u64, row_start) * 4;
                if (M == 1 and self.config.qmv_fast) {
                    self.kernels.dispatchGemvFp8V3(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        num_rows,
                        K,
                        0,
                    );
                } else if (M == 1 and self.config.gemv_b1) {
                    self.kernels.dispatchGemvFp8B1(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        num_rows,
                        K,
                        0,
                    );
                } else if (self.config.nax_v2 and M >= 64 and (@as(usize, M) * K * 2 <= self.scratch.half_act_buf.size)) {
                    self.kernels.dispatchGemmFp8Nax(
                        &self.ctx,
                        x_addr,
                        self.scratch.half_act_buf.gpu_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        M,
                        num_rows,
                        K,
                    );
                } else if (self.config.nax_v2 and M >= 17 and (@as(usize, M) * K * 2 <= self.scratch.half_act_buf.size)) {
                    self.kernels.dispatchGemmFp8Nax32x32(
                        &self.ctx,
                        x_addr,
                        self.scratch.half_act_buf.gpu_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        M,
                        num_rows,
                        K,
                    );
                } else if (self.config.moe_decode_v2 and M >= 4 and (@as(usize, M) * K * 2 <= self.scratch.half_act_buf.size)) {
                    self.kernels.dispatchGemmFp8NaxSmall(
                        &self.ctx,
                        x_addr,
                        self.scratch.half_act_buf.gpu_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        M,
                        num_rows,
                        K,
                    );
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    self.kernels.dispatchGemvFp8Mb(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        M,
                        num_rows,
                        K,
                        0,
                    );
                } else {
                    self.kernels.dispatchGemvFp8(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        y_addr,
                        M,
                        num_rows,
                        K,
                        0,
                    );
                }
            },
            .nvfp4 => {
                const w_off: u64 = @as(u64, row_start) * @as(u64, K / 2);
                const s_off: u64 = @as(u64, row_start) * @as(u64, K / constants.NVFP4_GROUP_SIZE);
                if (M == 1 and self.config.gemv_b1) {
                    self.kernels.dispatchGemvNvfp4B1(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        w.scale2.gpu_addr,
                        y_addr,
                        num_rows,
                        K,
                        false,
                    );
                } else if (self.config.nax_v2 and M >= self.config.nax_min_batch) {
                    if (M <= 16) {
                        self.kernels.dispatchGemmNvfp4Nax16x32(&self.ctx, x_addr, w.data.gpu_addr + w_off, w.scale.gpu_addr + s_off, w.scale2.gpu_addr, y_addr, M, num_rows, K, false);
                    } else if (M <= 32) {
                        self.kernels.dispatchGemmNvfp4Nax32x32(&self.ctx, x_addr, w.data.gpu_addr + w_off, w.scale.gpu_addr + s_off, w.scale2.gpu_addr, y_addr, M, num_rows, K, false);
                    } else if (M <= 63) {
                        self.kernels.dispatchGemmNvfp4Nax32x64(&self.ctx, x_addr, w.data.gpu_addr + w_off, w.scale.gpu_addr + s_off, w.scale2.gpu_addr, y_addr, M, num_rows, K, false);
                    } else {
                        self.kernels.dispatchGemmNvfp4Nax(&self.ctx, x_addr, w.data.gpu_addr + w_off, w.scale.gpu_addr + s_off, w.scale2.gpu_addr, y_addr, M, num_rows, K, false);
                    }
                } else if (self.config.nax_v2 and M >= 9 and M <= 16) {
                    self.kernels.dispatchGemmNvfp4Nax16x32(&self.ctx, x_addr, w.data.gpu_addr + w_off, w.scale.gpu_addr + s_off, w.scale2.gpu_addr, y_addr, M, num_rows, K, false);
                } else if (self.config.moe_decode_v2 and M >= 2) {
                    self.kernels.dispatchGemvNvfp4Mb(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        w.scale2.gpu_addr,
                        y_addr,
                        M,
                        num_rows,
                        K,
                        false,
                    );
                } else {
                    self.kernels.dispatchGemvNvfp4(
                        &self.ctx,
                        x_addr,
                        w.data.gpu_addr + w_off,
                        w.scale.gpu_addr + s_off,
                        w.scale2.gpu_addr,
                        y_addr,
                        M,
                        num_rows,
                        K,
                        false,
                    );
                }
            },
        }
    }

    fn encodePrefillAttnHalf(
        self: *Engine,
        layer_idx: usize,
        slot_id: u32,
        sub_pos: u32,
        B0_u32: u32,
        kv_mode_u32: u32,
        dummy_addr: u64,
        norm_addr: u64,
        qkvg_addr: u64,
        q_addr: u64,
        attn_addr: u64,
        o_dst_addr: u64,
    ) void {
        const lw = &self.weights.layers[layer_idx];
        const kvl = &self.kv.layers[layer_idx];
        const is_sliding_u32: u32 = if (lw.is_full_attention) 0 else 1;
        const use_rope_u32: u32 = is_sliding_u32;
        const k_sc_addr = if (kvl.k_scales.isEmpty()) dummy_addr else kvl.k_scales.gpu_addr;
        const v_sc_addr = if (kvl.v_scales.isEmpty()) dummy_addr else kvl.v_scales.gpu_addr;
        const gate_col_off: u32 = (LOCAL_Q_HEADS + 2 * LOCAL_KV_HEADS) * @as(u32, constants.HEAD_DIM);

        self.dispatchLinear(&lw.qkvg_proj, norm_addr, qkvg_addr, B0_u32);
        self.ctx.barrier();

        if (self.kv.paged) {
            self.kernels.dispatchQkNormRopeKvStorePaged(
                &self.ctx,
                qkvg_addr,
                q_addr,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                k_sc_addr,
                v_sc_addr,
                self.scratch.page_table.gpu_addr,
                self.scratch.seq_slots.gpu_addr,
                self.scratch.seq_pos.gpu_addr,
                .{
                    .B = B0_u32,
                    .HQ = LOCAL_Q_HEADS,
                    .HK = LOCAL_KV_HEADS,
                    .pos_offset = sub_pos,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                    .max_pages_per_seq = self.kv.max_pages_per_seq,
                    .single_slot_id = slot_id,
                    .batched_pos = 0,
                },
            );
            self.ctx.barrier();
            const fp_pg = kernels_mod.FlashPrefillPagedParams{
                .B = B0_u32,
                .HQ = LOCAL_Q_HEADS,
                .HK = LOCAL_KV_HEADS,
                .pos_offset = sub_pos,
                .kv_capacity = kvl.capacity,
                .is_sliding = is_sliding_u32,
                .kv_mode = kv_mode_u32,
                .gate_row_stride = LOCAL_QKVG_DIM,
                .gate_col_offset = gate_col_off,
                .max_pages_per_seq = self.kv.max_pages_per_seq,
                .slot_id = slot_id,
            };
            if (self.config.flash_prefill_v4 and kv_mode_u32 == 0) {
                self.kernels.dispatchFlashPrefillGqaGatePagedV4(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, self.scratch.page_table.gpu_addr, fp_pg);
            } else if (self.config.prefill_v5) {
                self.kernels.dispatchFlashPrefillGqaGatePagedV3(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, self.scratch.page_table.gpu_addr, fp_pg);
            } else {
                self.kernels.dispatchFlashPrefillGqaGatePaged(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, self.scratch.page_table.gpu_addr, fp_pg);
            }
        } else {
            self.kernels.dispatchQkNormRopeKvStore(
                &self.ctx,
                qkvg_addr,
                q_addr,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                k_sc_addr,
                v_sc_addr,
                .{
                    .B = B0_u32,
                    .HQ = LOCAL_Q_HEADS,
                    .HK = LOCAL_KV_HEADS,
                    .pos_offset = sub_pos,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                },
            );
            self.ctx.barrier();
            const fp_params = kernels_mod.FlashPrefillParams{
                .B = B0_u32,
                .HQ = LOCAL_Q_HEADS,
                .HK = LOCAL_KV_HEADS,
                .pos_offset = sub_pos,
                .kv_capacity = kvl.capacity,
                .is_sliding = is_sliding_u32,
                .kv_mode = kv_mode_u32,
                .gate_row_stride = LOCAL_QKVG_DIM,
                .gate_col_offset = gate_col_off,
            };
            if (self.config.flash_prefill_v4 and kv_mode_u32 == 0) {
                self.kernels.dispatchFlashPrefillGqaGateV4(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, fp_params);
            } else if (self.config.prefill_v5) {
                self.kernels.dispatchFlashPrefillGqaGateV3(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, fp_params);
            } else if (self.config.flash_prefill_v2) {
                self.kernels.dispatchFlashPrefillGqaGateV2(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, fp_params);
            } else {
                self.kernels.dispatchFlashPrefillGqaGate(&self.ctx, q_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, qkvg_addr, attn_addr, fp_params);
            }
        }
        self.ctx.barrier();
        self.dispatchLinear(&lw.o_proj, attn_addr, o_dst_addr, B0_u32);
    }

    fn dispatchLmHead(
        self: *Engine,
        x_addr: u64,
        logits_addr: u64,
        M: u32,
    ) void {
        const w = &self.weights.lm_head;
        const params = kernels_mod.LmHeadParams{
            .M = M,
            .V_local = LOCAL_VOCAB,
            .K = @intCast(constants.HIDDEN_SIZE),
            .group_size = 0,
            .output_multiplier = constants.OUTPUT_MULTIPLIER,
            .softcap = constants.FINAL_LOGIT_SOFTCAP,
        };
        if (M == 1 and (self.config.qmv_fast or self.config.gemv_b1)) {
            switch (w.format) {
                .bf16 => if (self.config.qmv_fast)
                    self.kernels.dispatchLmHeadBf16V3(&self.ctx, x_addr, w.data.gpu_addr, logits_addr, params)
                else
                    self.kernels.dispatchLmHeadBf16B1(&self.ctx, x_addr, w.data.gpu_addr, logits_addr, params),
                .fp8 => if (self.config.qmv_fast)
                    self.kernels.dispatchLmHeadFp8V3(&self.ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, logits_addr, params)
                else
                    self.kernels.dispatchLmHeadFp8B1(&self.ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, logits_addr, params),
                .nvfp4 => self.kernels.dispatchLmHeadNvfp4B1(&self.ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, logits_addr, params),
            }
            return;
        }
        if (M >= 4 and self.config.lm_head_nax and w.format == .bf16) {
            self.kernels.dispatchLmHeadBf16Nax(&self.ctx, x_addr, w.data.gpu_addr, logits_addr, params);
            return;
        }
        switch (w.format) {
            .bf16 => self.kernels.dispatchLmHeadBf16(&self.ctx, x_addr, w.data.gpu_addr, logits_addr, params),
            .fp8 => self.kernels.dispatchLmHeadFp8(&self.ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, logits_addr, params),
            .nvfp4 => self.kernels.dispatchLmHeadNvfp4(&self.ctx, x_addr, w.data.gpu_addr, w.scale.gpu_addr, w.scale2.gpu_addr, logits_addr, params),
        }
    }

    /// Unified dynamic MoE dispatch supporting all Phase 5/6/7 levers:
    /// P7-L2 (`moe_verify_v3`), P7-L3 (`fused_weights`), P7-L5 (`prefill_v3` BM=64), P6-L2/L3/L5.
    fn dispatchLayerMoeDynamic(
        self: *Engine,
        lw: *const weights_mod.LayerWeights,
        x_addr: u64,
        inds_addr: u64,
        mid_addr: u64,
        moe_dst_addr: u64,
        B: usize,
        B_u32: u32,
        MH_u32: u32,
    ) void {
        const exp = &lw.experts;
        const ep_on = self.weights.ep_moe;
        const num_exp_u32: u32 = if (ep_on) @intCast(constants.NUM_EXPERTS / 2) else @intCast(constants.NUM_EXPERTS);
        const inter_u32: u32 = if (ep_on) @intCast(constants.MOE_INTERMEDIATE_SIZE) else LOCAL_MOE_INTER;
        const ind_gu_opt: ?u64 = if (self.config.moe_compact_indirect) self.scratch.moe_indirect_args.gpu_addr else null;
        const ind_dn_opt: ?u64 = if (self.config.moe_compact_indirect) self.scratch.moe_indirect_args.gpu_addr + 16 else null;
        const prefill_ind_gu_opt: ?u64 = if (self.config.moe_compact_indirect and !ep_on) self.scratch.moe_indirect_args.gpu_addr else null;
        const prefill_ind_dn_opt: ?u64 = if (self.config.moe_compact_indirect and !ep_on) self.scratch.moe_indirect_args.gpu_addr + 16 else null;

        if (B >= self.config.effectiveMoePrefillMinBatch()) {
            const gu_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = inter_u32, .K = MH_u32, .num_experts = num_exp_u32 };
            const dn_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = MH_u32, .K = inter_u32, .num_experts = num_exp_u32 };
            const tile_n: u32 = if (exp.format == .fp8) 4 else 64;
            if (ep_on) {
                self.kernels.dispatchMoeBuildBucketsEp(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                    self.config.rank,
                );
            } else if (self.config.moe_compact_indirect) {
                self.kernels.dispatchMoeBuildBucketsCompact(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.moe_indirect_args.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                    (gu_p.N + tile_n - 1) / tile_n,
                    (dn_p.N + tile_n - 1) / tile_n,
                );
            } else {
                self.kernels.dispatchMoeBuildBuckets(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                );
            }
            self.ctx.barrier();

            const use_seg128 = self.config.moe_prefill_seg128 and exp.fused_gate_up and prefill_ind_gu_opt == null and (exp.format == .nvfp4 or exp.format == .bf16);
            const use_bm64 = !use_seg128 and self.config.prefill_v3 and B >= 1536 and exp.format == .nvfp4;
            const use_bm64_flat = !use_seg128 and self.config.prefill_v5 and use_bm64 and exp.fused_gate_up and prefill_ind_gu_opt == null;
            if (use_seg128) {
                self.kernels.dispatchMoeBuildWorkTiles128(
                    &self.ctx,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.moe_work_tiles.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                );
                self.ctx.barrier();
            } else if (use_bm64_flat) {
                self.kernels.dispatchMoeBuildWorkTiles(
                    &self.ctx,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.moe_work_tiles.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                );
                self.ctx.barrier();
            }
            const max_seg128_tiles: u32 = @intCast(@as(usize, num_exp_u32) + (B * constants.TOP_K + 127) / 128);
            const max_flat_tiles: u32 = @intCast(@as(usize, num_exp_u32) + (B * constants.TOP_K) / 64);
            switch (exp.format) {
                .nvfp4 => {
                    if (use_seg128) {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4Seg128(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, exp.gate_up_scale.gpu_addr, exp.gate_up_scale2.gpu_addr, mid_addr, self.scratch.moe_work_tiles.gpu_addr, max_seg128_tiles, gu_p);
                    } else if (use_bm64_flat) {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4Bm64Flat(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, exp.gate_up_scale.gpu_addr, exp.gate_up_scale2.gpu_addr, mid_addr, self.scratch.moe_work_tiles.gpu_addr, max_flat_tiles, gu_p);
                    } else if (exp.fused_gate_up) {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4Fused(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, exp.gate_up_scale.gpu_addr, exp.gate_up_scale2.gpu_addr, mid_addr, use_bm64, prefill_ind_gu_opt, gu_p);
                    } else if (use_bm64) {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4Bm64(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, prefill_ind_gu_opt, gu_p);
                    } else if (prefill_ind_gu_opt) |ind_gu| {
                        if (self.config.nax_v2) {
                            self.kernels.dispatchMoePrefillGateUpSwigluNvfp4V2Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, ind_gu, gu_p);
                        } else {
                            self.kernels.dispatchMoePrefillGateUpSwigluNvfp4Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, ind_gu, gu_p);
                        }
                    } else if (self.config.nax_v2) {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4V2(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, gu_p);
                    } else {
                        self.kernels.dispatchMoePrefillGateUpSwigluNvfp4(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, gu_p);
                    }
                    self.ctx.barrier();
                    if (use_seg128) {
                        self.kernels.dispatchMoePrefillDownNvfp4Seg128(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, self.scratch.moe_work_tiles.gpu_addr, max_seg128_tiles, dn_p);
                    } else if (use_bm64_flat) {
                        self.kernels.dispatchMoePrefillDownNvfp4Bm64Flat(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, self.scratch.moe_work_tiles.gpu_addr, max_flat_tiles, dn_p);
                    } else if (use_bm64) {
                        self.kernels.dispatchMoePrefillDownNvfp4Bm64(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, prefill_ind_dn_opt, dn_p);
                    } else if (prefill_ind_dn_opt) |ind_dn| {
                        self.kernels.dispatchMoePrefillDownNvfp4Indirect(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, ind_dn, dn_p);
                    } else {
                        self.kernels.dispatchMoePrefillDownNvfp4(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, dn_p);
                    }
                },
                .bf16 => {
                    if (use_seg128) {
                        self.kernels.dispatchMoePrefillGateUpSwigluBf16Seg128(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, mid_addr, self.scratch.moe_work_tiles.gpu_addr, max_seg128_tiles, gu_p);
                    } else if (exp.fused_gate_up) {
                        self.kernels.dispatchMoePrefillGateUpSwigluBf16Fused(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, mid_addr, prefill_ind_gu_opt, gu_p);
                    } else if (prefill_ind_gu_opt) |ind_gu| {
                        self.kernels.dispatchMoePrefillGateUpSwigluBf16Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, ind_gu, gu_p);
                    } else {
                        self.kernels.dispatchMoePrefillGateUpSwigluBf16(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, gu_p);
                    }
                    self.ctx.barrier();
                    if (use_seg128) {
                        self.kernels.dispatchMoePrefillDownBf16Seg128(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, self.scratch.moe_work_tiles.gpu_addr, max_seg128_tiles, dn_p);
                    } else if (prefill_ind_dn_opt) |ind_dn| {
                        self.kernels.dispatchMoePrefillDownBf16Indirect(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, ind_dn, dn_p);
                    } else {
                        self.kernels.dispatchMoePrefillDownBf16(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, dn_p);
                    }
                },
                .fp8 => {
                    if (prefill_ind_gu_opt) |ind_gu| {
                        self.kernels.dispatchMoePrefillGateUpSwigluFp8Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, mid_addr, ind_gu, gu_p);
                        self.ctx.barrier();
                        self.kernels.dispatchMoePrefillDownFp8Indirect(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, moe_dst_addr, prefill_ind_dn_opt.?, dn_p);
                    } else {
                        self.kernels.dispatchMoePrefillGateUpSwigluFp8(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, mid_addr, gu_p);
                        self.ctx.barrier();
                        self.kernels.dispatchMoePrefillDownFp8(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, moe_dst_addr, dn_p);
                    }
                },
            }
        } else if ((self.config.moe_verify_dedup and B >= 2 and exp.format != .fp8) or (ep_on and exp.format != .fp8)) {
            const gu_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = inter_u32, .K = MH_u32, .num_experts = num_exp_u32 };
            const dn_p = kernels_mod.MoePrefillParams{ .B = B_u32, .N = MH_u32, .K = inter_u32, .num_experts = num_exp_u32 };
            const use_v3 = self.config.moe_verify_v3;
            const dn_tile: u32 = if (use_v3) 8 else 4;
            if (ep_on and self.config.moe_compact_indirect) {
                self.kernels.dispatchMoeBuildBucketsEpCompact(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.moe_indirect_args.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                    (gu_p.N + 3) / 4,
                    (dn_p.N + dn_tile - 1) / dn_tile,
                    self.config.rank,
                );
            } else if (ep_on) {
                self.kernels.dispatchMoeBuildBucketsEp(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                    self.config.rank,
                );
            } else if (self.config.moe_compact_indirect) {
                self.kernels.dispatchMoeBuildBucketsCompact(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.moe_indirect_args.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                    (gu_p.N + 3) / 4,
                    (dn_p.N + dn_tile - 1) / dn_tile,
                );
            } else {
                self.kernels.dispatchMoeBuildBuckets(
                    &self.ctx,
                    inds_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    B_u32 * @as(u32, constants.TOP_K),
                    num_exp_u32,
                );
            }
            self.ctx.barrier();

            switch (exp.format) {
                .nvfp4 => {
                    if (exp.fused_gate_up) {
                        self.kernels.dispatchMoeVerifyGateUpSwigluNvfp4Fused(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, exp.gate_up_scale.gpu_addr, exp.gate_up_scale2.gpu_addr, mid_addr, ind_gu_opt, gu_p);
                    } else if (use_v3) {
                        self.kernels.dispatchMoeVerifyGateUpSwigluNvfp4V3(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, ind_gu_opt, gu_p);
                    } else if (ind_gu_opt) |ind_gu| {
                        self.kernels.dispatchMoeVerifyGateUpSwigluNvfp4Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, ind_gu, gu_p);
                    } else {
                        self.kernels.dispatchMoeVerifyGateUpSwigluNvfp4(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, gu_p);
                    }
                    self.ctx.barrier();
                    if (use_v3) {
                        self.kernels.dispatchMoeVerifyDownNvfp4V3(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, ind_dn_opt, dn_p);
                    } else if (ind_dn_opt) |ind_dn| {
                        self.kernels.dispatchMoeVerifyDownNvfp4Indirect(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, ind_dn, dn_p);
                    } else {
                        self.kernels.dispatchMoeVerifyDownNvfp4(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, dn_p);
                    }
                },
                .bf16 => {
                    if (exp.fused_gate_up) {
                        self.kernels.dispatchMoeVerifyGateUpSwigluBf16Fused(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_up_data.gpu_addr, mid_addr, ind_gu_opt, gu_p);
                    } else if (use_v3) {
                        self.kernels.dispatchMoeVerifyGateUpSwigluBf16V3(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, ind_gu_opt, gu_p);
                    } else if (ind_gu_opt) |ind_gu| {
                        self.kernels.dispatchMoeVerifyGateUpSwigluBf16Indirect(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, ind_gu, gu_p);
                    } else {
                        self.kernels.dispatchMoeVerifyGateUpSwigluBf16(&self.ctx, x_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, gu_p);
                    }
                    self.ctx.barrier();
                    if (use_v3) {
                        self.kernels.dispatchMoeVerifyDownBf16V3(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, ind_dn_opt, dn_p);
                    } else if (ind_dn_opt) |ind_dn| {
                        self.kernels.dispatchMoeVerifyDownBf16Indirect(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, ind_dn, dn_p);
                    } else {
                        self.kernels.dispatchMoeVerifyDownBf16(&self.ctx, mid_addr, self.scratch.expert_offsets.gpu_addr, self.scratch.sorted_routes.gpu_addr, exp.down_data.gpu_addr, moe_dst_addr, dn_p);
                    }
                },
                .fp8 => unreachable,
            }
        } else {
            switch (exp.format) {
                .nvfp4 => {
                    if (exp.fused_gate_up) {
                        self.kernels.dispatchMoeGateUpSwigluNvfp4Fused(&self.ctx, x_addr, inds_addr, exp.gate_up_data.gpu_addr, exp.gate_up_scale.gpu_addr, exp.gate_up_scale2.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K);
                    } else if (self.config.moe_decode_v2) {
                        self.kernels.dispatchMoeGateUpSwigluNvfp4V2(&self.ctx, x_addr, inds_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K);
                    } else {
                        self.kernels.dispatchMoeGateUpSwigluNvfp4(&self.ctx, x_addr, inds_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.gate_scale2.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, exp.up_scale2.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K);
                    }
                    self.ctx.barrier();
                    if (self.config.moe_decode_v2) {
                        self.kernels.dispatchMoeDownNvfp4V2(&self.ctx, mid_addr, inds_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, B_u32, MH_u32, LOCAL_MOE_INTER, constants.TOP_K);
                    } else {
                        self.kernels.dispatchMoeDownNvfp4(&self.ctx, mid_addr, inds_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, exp.down_scale2.gpu_addr, moe_dst_addr, B_u32, MH_u32, LOCAL_MOE_INTER, constants.TOP_K);
                    }
                },
                .bf16 => {
                    if (exp.fused_gate_up) {
                        self.kernels.dispatchMoeGateUpSwigluBf16Fused(&self.ctx, x_addr, inds_addr, exp.gate_up_data.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K);
                    } else {
                        self.kernels.dispatchMoeGateUpSwigluBf16(&self.ctx, x_addr, inds_addr, exp.gate_data.gpu_addr, exp.up_data.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K);
                    }
                    self.ctx.barrier();
                    self.kernels.dispatchMoeDownBf16(&self.ctx, mid_addr, inds_addr, exp.down_data.gpu_addr, moe_dst_addr, B_u32, MH_u32, LOCAL_MOE_INTER, constants.TOP_K);
                },
                .fp8 => {
                    self.kernels.dispatchMoeGateUpSwigluFp8(&self.ctx, x_addr, inds_addr, exp.gate_data.gpu_addr, exp.gate_scale.gpu_addr, exp.up_data.gpu_addr, exp.up_scale.gpu_addr, mid_addr, B_u32, LOCAL_MOE_INTER, MH_u32, constants.TOP_K, 0);
                    self.ctx.barrier();
                    self.kernels.dispatchMoeDownFp8(&self.ctx, mid_addr, inds_addr, exp.down_data.gpu_addr, exp.down_scale.gpu_addr, moe_dst_addr, B_u32, MH_u32, LOCAL_MOE_INTER, constants.TOP_K, 0);
                },
            }
        }
    }

    // ========================================================================
    // Core Forward Pass (Runs in Exact SPMD Lockstep on Rank 0 & Rank 1)
    // ========================================================================

    pub const TreeVerifyContext = struct {
        tree_masks: [16]u16 = @splat(0xFFFF),
        pos_deltas: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
    };

    pub const TreeWirePayload = extern struct {
        tokens: [16]u32 = @splat(0),
        tree_masks: [16]u16 = @splat(0xFFFF),
        pos_deltas: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
    };

    /// Executes a single forward pass of `B` tokens (`1 <= B <= max_chunk`) at `pos_offset`.
    /// - If `embeds_bf16_ready` is false, reads `B` token IDs from `self.scratch.token_ids`.
    /// - If `embeds_bf16_ready` is true, reads `[B, 8192]` BF16 from `self.scratch.branch_buf`.
    /// - Advances `self.kv_len` to `pos_offset + B`.
    pub fn forwardChunkLocked(
        self: *Engine,
        B: usize,
        pos_offset: usize,
        embeds_bf16_ready: bool,
        flags: u32,
        logits_count: usize,
    ) !void {
        return self.forwardChunkForSlotExLocked(B, pos_offset, 0, embeds_bf16_ready, flags, logits_count, false, null);
    }

    pub fn forwardChunkForSlotLocked(
        self: *Engine,
        B: usize,
        pos_offset: usize,
        slot_id: u32,
        embeds_bf16_ready: bool,
        flags: u32,
        logits_count: usize,
        batched_decode: bool,
    ) !void {
        return self.forwardChunkForSlotExLocked(B, pos_offset, slot_id, embeds_bf16_ready, flags, logits_count, batched_decode, null);
    }

    pub fn forwardChunkForSlotExLocked(
        self: *Engine,
        B: usize,
        pos_offset: usize,
        slot_id: u32,
        embeds_bf16_ready: bool,
        flags: u32,
        logits_count: usize,
        batched_decode: bool,
        tree_opt: ?*const TreeVerifyContext,
    ) !void {
        tiger.assertAlways(B > 0 and B <= self.scratch.max_chunk, "forwardChunk B within scratch");
        if (!batched_decode) {
            tiger.assertAlways(pos_offset + B <= self.kv.max_ctx, "forwardChunk within max_ctx");
            if (tree_opt != null) {
                tiger.assertAlways(B <= spec_tree.MAX_TREE_NODES, "tree verify B <= MAX_TREE_NODES");
            }
        } else {
            tiger.assertAlways(self.kv.paged and B <= MAX_DECODE_B, "batched_decode requires paged KV and B <= MAX_DECODE_B");
            tiger.assertAlways(tree_opt == null, "batched_decode and tree_opt are mutually exclusive");
        }

        const B_u32: u32 = @intCast(B);
        const pos_u32: u32 = @intCast(pos_offset);
        const H_u32: u32 = @intCast(constants.HIDDEN_SIZE);
        const MH_u32: u32 = @intCast(constants.MOE_HIDDEN_SIZE);
        const kv_mode_u32 = kernels_mod.kvModeToU32(self.kv.mode);
        const num_layers = self.weights.num_loaded_layers;
        const dummy_addr = self.scratch.dummy_zero.gpu_addr;

        // For batched multi-slot decode, compute max sequence length across the batch for Split-K sizing
        var batched_max_kv: usize = pos_offset + B;
        if (batched_decode) {
            batched_max_kv = 1;
            const pos_slice = self.scratch.seq_pos.asConstSlice(u32)[0..B];
            for (pos_slice) |p| {
                if (@as(usize, p) + 1 > batched_max_kv) batched_max_kv = @as(usize, p) + 1;
            }
        }

        // Ping-pong FP32 residual stream pointers
        var h_cur = self.scratch.h_a;
        var h_alt = self.scratch.h_b;

        // Split pre/post expert projections across TP ranks on single-token decode when enabled (Lever L2)
        const split_exp = self.config.split_expert_projs_decode and (self.config.world_size == 2) and (B == 1);

        // Zero-copy RDMA send buffer eligibility check + Dual-Size Ping-Pong Streamed RDMA!
        const ep_on = self.weights.ep_moe;
        const o_bytes = B * constants.HIDDEN_SIZE * 2;
        const moe_rdma_elems = if (ep_on) (B * constants.MOE_HIDDEN_SIZE) else (B * constants.TOP_K * constants.MOE_HIDDEN_SIZE);
        const moe_down_bytes = moe_rdma_elems * 2;
        const use_zc_o = (self.zc_send != null) and (o_bytes <= self.zc_send.?.size());
        const use_zc_moe = (self.zc_send != null) and (moe_down_bytes <= self.zc_send.?.size());
        const use_prefill_v4 = self.config.prefill_v4 and self.rdma != null and B >= 3584 and !batched_decode and tree_opt == null and self.layer_arg_bank == null and self.tap_layer_mask == 0 and self.weights.layers[0].o_proj.format != .fp8;
        const use_stream_pp = self.config.rdma_stream_pp and self.rdma != null and !use_prefill_v4 and !split_exp and self.zc_send != null and self.zc_send_1 != null and (o_bytes <= self.rdma.?.streamMaxBytes()) and (moe_down_bytes <= self.rdma.?.streamMaxBytes());

        // Prepare initial stream `h_cur` (FP32) + layer 0 `norm_buf` (BF16)
        if (embeds_bf16_ready) {
            // Convert spliced [B, 8192] BF16 in branch_buf -> FP32 in h_cur on host unified memory
            const src_bf16 = self.scratch.branch_buf.asConstSlice(u16)[0 .. B * constants.HIDDEN_SIZE];
            const dst_f32 = h_cur.asSlice(f32)[0 .. B * constants.HIDDEN_SIZE];
            for (src_bf16, 0..) |bval, idx| {
                dst_f32[idx] = weights_mod.bf16ToF32(bval);
            }
        }

        // Start CmdBuf for Embedding/Pre-Norm + Layer 0 Attention
        const prof_on = self.config.profile;
        const prof: *ProfileBucket = if (B == 1) &self.prof_decode else &self.prof_prefill;
        if (prof_on) {
            prof.calls += 1;
            prof.tokens += B;
        }
        var t_seg: u64 = if (prof_on) nowNs() else 0;

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        if (embeds_bf16_ready) {
            self.kernels.dispatchRmsNormF32ToBf16(
                &self.ctx,
                h_cur.gpu_addr,
                self.weights.layers[0].input_layernorm.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                B_u32,
                H_u32,
                constants.RMS_NORM_EPS,
            );
        } else {
            self.kernels.dispatchEmbedTokensNorm(
                &self.ctx,
                self.scratch.token_ids.gpu_addr,
                self.weights.embed_tokens.gpu_addr,
                self.weights.layers[0].input_layernorm.gpu_addr,
                h_cur.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                .{ .B = B_u32, .D = H_u32, .do_pre_norm = 1 },
            );
        }
        self.ctx.barrier();

        // Sync static arg-table bank dynamic destinations (o_proj -> slot 0, moe_down -> slot 1 when stream_pp!)
        const step_o_dst = if (use_zc_o) self.zc_send.?.gpuAddr() else self.scratch.branch_buf.gpu_addr;
        const step_moe_dst = if (use_stream_pp) self.zc_send_1.?.gpuAddr() else if (use_zc_moe) self.zc_send.?.gpuAddr() else self.scratch.moe_down.gpu_addr;
        if (self.layer_arg_bank) |*bank| {
            bank.syncDynamicDsts(&self.weights, step_o_dst, step_moe_dst);
        }

        // --------------------------------------------------------------------
        // Main 62-Layer Transformer Loop
        // --------------------------------------------------------------------
        // Arm Dual-Size Zero-Barrier Ping-Pong Streamed RDMA once per forward pass (124 -> 1 barrier!)
        if (use_stream_pp) {
            try self.rdma.?.streamBeginDual(o_bytes, moe_down_bytes);
        }
        if (use_prefill_v4) {
            // Phase 9 + Phase 18+: Cross-layer causal double-buffered prefill pipeline (BOTH odd & even B!)
            const B0: usize = B / 2;
            const B1: usize = B - B0;
            const B0_u32: u32 = @intCast(B0);
            const B1_u32: u32 = @intCast(B1);
            const r = &(self.rdma.?);
            const pos0 = pos_u32;
            const pos1 = pos_u32 + B0_u32;

            // Strictly <=1 GPU CB runs at a time, so GPU-internal ephemeral scratch reuses base offset 0 for mb1!
            tiger.assertAlways(B1 <= self.scratch.max_ephem_chunk, "prefill_v4 B1 fits ephemeral scratch");
            const qkvg_off1: u64 = 0;
            const q_off1: u64 = 0;
            const attn_off1: u64 = 0;
            const br_off1: u64 = @as(u64, B0) * constants.HIDDEN_SIZE * 2;
            const h_off1: u64 = @as(u64, B0) * constants.HIDDEN_SIZE * 4;
            const norm_off1: u64 = br_off1;
            const rlog_off1: u64 = 0;
            const ind_off1: u64 = 0;
            const ew_off1: u64 = @as(u64, B0) * constants.TOP_K * 4;
            const pre_off1: u64 = 0;
            const mid_off1: u64 = 0;
            const dn_off1: u64 = if (ep_on) 0 else @as(u64, B0) * constants.TOP_K * constants.MOE_HIDDEN_SIZE * 2;
            const comb_off1: u64 = @as(u64, B0) * constants.MOE_HIDDEN_SIZE * 2;
            const br_elems0 = B0 * constants.HIDDEN_SIZE;
            const br_elems1 = B1 * constants.HIDDEN_SIZE;
            const dn_elems0 = if (ep_on) (B0 * constants.MOE_HIDDEN_SIZE) else (B0 * constants.TOP_K * constants.MOE_HIDDEN_SIZE);
            const dn_elems1 = if (ep_on) (B1 * constants.MOE_HIDDEN_SIZE) else (B1 * constants.TOP_K * constants.MOE_HIDDEN_SIZE);
            const br_ptr = self.scratch.branch_buf.asSlice(u16).ptr;
            const dn_ptr = if (ep_on) self.scratch.moe_combined.asSlice(u16).ptr else self.scratch.moe_down.asSlice(u16).ptr;

            // Prologue: Layer 0 Attn(mb0) inside the already-open embed CB, then Attn(mb1) overlapped with RDMA o_proj(mb0)!
            var v4_b0_rdma: u64 = 0;
            var v4_b0_wait: u64 = 0;
            var v4_b1_rdma: u64 = 0;
            var v4_b1_wait: u64 = 0;
            var v4_c0_rdma: u64 = 0;
            var v4_c0_wait: u64 = 0;
            var v4_c1_rdma: u64 = 0;
            var v4_c1_wait: u64 = 0;
            const v4_t0: u64 = if (prof_on) nowNs() else 0;
            self.encodePrefillAttnHalf(0, slot_id, pos0, B0_u32, kv_mode_u32, dummy_addr, self.scratch.norm_buf.gpu_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.q_buf.gpu_addr, self.scratch.attn_out.gpu_addr, self.scratch.branch_buf.gpu_addr);
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();

            self.kernels.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.encodePrefillAttnHalf(0, slot_id, pos1, B1_u32, kv_mode_u32, dummy_addr, self.scratch.norm_buf.gpu_addr + norm_off1, self.scratch.qkvg_buf.gpu_addr + qkvg_off1, self.scratch.q_buf.gpu_addr + q_off1, self.scratch.attn_out.gpu_addr + attn_off1, self.scratch.branch_buf.gpu_addr + br_off1);
            self.ctx.encEnd();
            const t_init = self.ctx.submitAsync();
            try r.allReduceSumBf16(br_ptr, br_ptr, br_elems0);
            try self.ctx.waitTicket(t_init);

            for (0..num_layers) |l| {
                const lw = &self.weights.layers[l];
                const has_next = (l + 1 < num_layers);
                const next_norm_addr = if (has_next) self.weights.layers[l + 1].input_layernorm.gpu_addr else dummy_addr;
                const ffn_flags: u32 = 1 | (if (has_next) @as(u32, 2) else @as(u32, 0));

                // Segment B(mb0) overlapped with RDMA o_proj(mb1)
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, dummy_addr, lw.pre_feedforward_layernorm.gpu_addr, h_alt.gpu_addr, self.scratch.norm_buf.gpu_addr, .{ .B = B0_u32, .D = H_u32, .flags = 2 });
                self.ctx.barrier();
                self.kernels.dispatchRouterGemvF32(&self.ctx, self.scratch.norm_buf.gpu_addr, lw.router_weight.gpu_addr, self.scratch.router_logits.gpu_addr, B0_u32, @intCast(constants.NUM_EXPERTS), H_u32);
                self.dispatchLinear(&lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr, self.scratch.moe_pre_raw.gpu_addr, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchExpertRouting(&self.ctx, self.scratch.router_logits.gpu_addr, lw.router_bias.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.expert_weights.gpu_addr, .{ .B = B0_u32 });
                self.kernels.dispatchRmsNormBf16(&self.ctx, self.scratch.moe_pre_raw.gpu_addr, lw.pre_expert_norm.gpu_addr, self.scratch.moe_pre_norm.gpu_addr, B0_u32, MH_u32, constants.RMS_NORM_EPS);
                self.ctx.barrier();
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.moe_mid.gpu_addr, self.scratch.moe_down.gpu_addr, B0, B0_u32, MH_u32);
                if (ep_on) {
                    self.ctx.barrier();
                    self.kernels.dispatchPostExpertNormCombineEp(&self.ctx, self.scratch.moe_down.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr, .{ .B = B0_u32, .rank = self.config.rank });
                }
                self.ctx.encEnd();
                const t2 = self.ctx.submitAsync();
                const tp0: u64 = if (prof_on) nowNs() else 0;
                try r.allReduceSumBf16(br_ptr + br_elems0, br_ptr + br_elems0, br_elems1);
                const tp1: u64 = if (prof_on) nowNs() else 0;
                try self.ctx.waitTicket(t2);
                if (prof_on) {
                    v4_b0_rdma += tp1 - tp0;
                    v4_b0_wait += nowNs() - tp1;
                }

                // Segment B(mb1) overlapped with RDMA moe_down(mb0)
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr + br_off1, h_cur.gpu_addr + h_off1, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, dummy_addr, lw.pre_feedforward_layernorm.gpu_addr, h_alt.gpu_addr + h_off1, self.scratch.norm_buf.gpu_addr + norm_off1, .{ .B = B1_u32, .D = H_u32, .flags = 2 });
                self.ctx.barrier();
                self.kernels.dispatchRouterGemvF32(&self.ctx, self.scratch.norm_buf.gpu_addr + norm_off1, lw.router_weight.gpu_addr, self.scratch.router_logits.gpu_addr + rlog_off1, B1_u32, @intCast(constants.NUM_EXPERTS), H_u32);
                self.dispatchLinear(&lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr + norm_off1, self.scratch.moe_pre_raw.gpu_addr + pre_off1, B1_u32);
                self.ctx.barrier();
                self.kernels.dispatchExpertRouting(&self.ctx, self.scratch.router_logits.gpu_addr + rlog_off1, lw.router_bias.gpu_addr, self.scratch.expert_inds.gpu_addr + ind_off1, self.scratch.expert_weights.gpu_addr + ew_off1, .{ .B = B1_u32 });
                self.kernels.dispatchRmsNormBf16(&self.ctx, self.scratch.moe_pre_raw.gpu_addr + pre_off1, lw.pre_expert_norm.gpu_addr, self.scratch.moe_pre_norm.gpu_addr + pre_off1, B1_u32, MH_u32, constants.RMS_NORM_EPS);
                self.ctx.barrier();
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr + pre_off1, self.scratch.expert_inds.gpu_addr + ind_off1, self.scratch.moe_mid.gpu_addr + mid_off1, self.scratch.moe_down.gpu_addr + dn_off1, B1, B1_u32, MH_u32);
                if (ep_on) {
                    self.ctx.barrier();
                    self.kernels.dispatchPostExpertNormCombineEp(&self.ctx, self.scratch.moe_down.gpu_addr + dn_off1, self.scratch.expert_inds.gpu_addr + ind_off1, self.scratch.expert_weights.gpu_addr + ew_off1, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr + comb_off1, .{ .B = B1_u32, .rank = self.config.rank });
                }
                self.ctx.encEnd();
                const t3 = self.ctx.submitAsync();
                const tp2: u64 = if (prof_on) nowNs() else 0;
                try r.allReduceSumBf16(dn_ptr, dn_ptr, dn_elems0);
                const tp3: u64 = if (prof_on) nowNs() else 0;
                try self.ctx.waitTicket(t3);
                if (prof_on) {
                    v4_b1_rdma += tp3 - tp2;
                    v4_b1_wait += nowNs() - tp3;
                }
                std.mem.swap(GpuSlice, &h_cur, &h_alt);

                // Segment C(mb0) + NEXT LAYER Attn(mb0) overlapped with RDMA moe_down(mb1) (134 MiB!)
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                if (!ep_on) {
                    self.kernels.dispatchPostExpertNormCombine(&self.ctx, self.scratch.moe_down.gpu_addr, self.scratch.expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr, .{ .B = B0_u32 });
                    self.ctx.barrier();
                }
                self.dispatchLinear(&lw.post_expert_proj, self.scratch.moe_combined.gpu_addr, self.scratch.branch_buf.gpu_addr, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, next_norm_addr, h_alt.gpu_addr, self.scratch.norm_buf.gpu_addr, .{ .B = B0_u32, .D = H_u32, .flags = ffn_flags });
                if (has_next) {
                    self.ctx.barrier();
                    self.encodePrefillAttnHalf(l + 1, slot_id, pos0, B0_u32, kv_mode_u32, dummy_addr, self.scratch.norm_buf.gpu_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.q_buf.gpu_addr, self.scratch.attn_out.gpu_addr, self.scratch.branch_buf.gpu_addr);
                }
                self.ctx.encEnd();
                const t4 = self.ctx.submitAsync();
                const tp4: u64 = if (prof_on) nowNs() else 0;
                try r.allReduceSumBf16(dn_ptr + dn_elems0, dn_ptr + dn_elems0, dn_elems1);
                const tp5: u64 = if (prof_on) nowNs() else 0;
                try self.ctx.waitTicket(t4);
                if (prof_on) {
                    v4_c0_rdma += tp5 - tp4;
                    v4_c0_wait += nowNs() - tp5;
                }

                // Segment C(mb1) + optional tap copy + NEXT LAYER Attn(mb1) overlapped with NEXT LAYER RDMA o_proj(mb0)!
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                if (!ep_on) {
                    self.kernels.dispatchPostExpertNormCombine(&self.ctx, self.scratch.moe_down.gpu_addr + dn_off1, self.scratch.expert_weights.gpu_addr + ew_off1, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr + pre_off1, .{ .B = B1_u32 });
                    self.ctx.barrier();
                }
                const c1_comb_off = if (ep_on) comb_off1 else pre_off1;
                self.dispatchLinear(&lw.post_expert_proj, self.scratch.moe_combined.gpu_addr + c1_comb_off, self.scratch.branch_buf.gpu_addr + br_off1, B1_u32);
                self.ctx.barrier();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr + br_off1, h_cur.gpu_addr + h_off1, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, next_norm_addr, h_alt.gpu_addr + h_off1, self.scratch.norm_buf.gpu_addr + norm_off1, .{ .B = B1_u32, .D = H_u32, .flags = ffn_flags });
                std.mem.swap(GpuSlice, &h_cur, &h_alt);

                if ((flags & CtrlFlags.CAPTURE_TAPS) != 0) {
                    if (self.spec) |*sp| {
                        if (sp.tapSlotForLayer(l)) |slot| {
                            if (sp.dk) |*dk| {
                                self.ctx.barrier();
                                const n_tap: usize = @min(B, sp.max_ctx_batch);
                                const tap_off_bytes: u64 = @as(u64, B - n_tap) * constants.HIDDEN_SIZE * 4;
                                dk.dispatchTapCopy(&self.ctx, h_cur.gpu_addr + tap_off_bytes, sp.tap_buf.gpu_addr, @intCast(n_tap), slot);
                            }
                        }
                    }
                }
                if (has_next) {
                    self.ctx.barrier();
                    self.encodePrefillAttnHalf(l + 1, slot_id, pos1, B1_u32, kv_mode_u32, dummy_addr, self.scratch.norm_buf.gpu_addr + norm_off1, self.scratch.qkvg_buf.gpu_addr + qkvg_off1, self.scratch.q_buf.gpu_addr + q_off1, self.scratch.attn_out.gpu_addr + attn_off1, self.scratch.branch_buf.gpu_addr + br_off1);
                    self.ctx.encEnd();
                    const t5 = self.ctx.submitAsync();
                    const tp6: u64 = if (prof_on) nowNs() else 0;
                    try r.allReduceSumBf16(br_ptr, br_ptr, br_elems0);
                    const tp7: u64 = if (prof_on) nowNs() else 0;
                    try self.ctx.waitTicket(t5);
                    if (prof_on) {
                        v4_c1_rdma += tp7 - tp6;
                        v4_c1_wait += nowNs() - tp7;
                    }
                } else {
                    // Final layer leaves CB open to fuse into final_norm + lm_head!
                    self.ctx.barrier();
                }
            }
            if (prof_on) {
                const v4_tot = @as(f64, @floatFromInt(nowNs() - v4_t0)) / 1e6;
                std.debug.print(
                    "[profile-v4] rank={d} B={d} tot={d:.1}ms | B0(o_rdma={d:.1},gpu_w={d:.1}) | B1(dn_rdma={d:.1},gpu_w={d:.1}) | C0(dn_rdma={d:.1},gpu_w={d:.1}) | C1(o_rdma={d:.1},gpu_w={d:.1})\n",
                    .{
                        self.config.rank, B, v4_tot,
                        @as(f64, @floatFromInt(v4_b0_rdma)) / 1e6, @as(f64, @floatFromInt(v4_b0_wait)) / 1e6,
                        @as(f64, @floatFromInt(v4_b1_rdma)) / 1e6, @as(f64, @floatFromInt(v4_b1_wait)) / 1e6,
                        @as(f64, @floatFromInt(v4_c0_rdma)) / 1e6, @as(f64, @floatFromInt(v4_c0_wait)) / 1e6,
                        @as(f64, @floatFromInt(v4_c1_rdma)) / 1e6, @as(f64, @floatFromInt(v4_c1_wait)) / 1e6,
                    },
                );
                t_seg = nowNs();
            }
        } else {
            tiger.assertAlways(B <= self.scratch.max_ephem_chunk, "non-v4 B fits ephemeral scratch");
            for (0..num_layers) |l| {
            const lw = &self.weights.layers[l];
            const kvl = &self.kv.layers[l];
            const lt: ?*const LayerArgTables = if (self.layer_arg_bank) |*bank| &bank.layers[l] else null;
            const is_sliding_u32: u32 = if (lw.is_full_attention) 0 else 1;
            const use_rope_u32: u32 = is_sliding_u32;

            // --- Segment A: Self-Attention (already inside an active command buffer!) ---
            if (lt) |t| {
                self.dispatchLinearStatic(t.at_qkvg, &lw.qkvg_proj, self.scratch.norm_buf.gpu_addr, self.scratch.qkvg_buf.gpu_addr, B_u32);
            } else {
                self.dispatchLinear(&lw.qkvg_proj, self.scratch.norm_buf.gpu_addr, self.scratch.qkvg_buf.gpu_addr, B_u32);
            }
            self.ctx.barrier();

            const k_sc_addr = if (kvl.k_scales.isEmpty()) dummy_addr else kvl.k_scales.gpu_addr;
            const v_sc_addr = if (kvl.v_scales.isEmpty()) dummy_addr else kvl.v_scales.gpu_addr;

            const gate_col_off: u32 = (LOCAL_Q_HEADS + 2 * LOCAL_KV_HEADS) * @as(u32, constants.HEAD_DIM);
            if (tree_opt) |tctx| {
                // P7-L6: Tree QK-Norm + RoPE (at logical pos_offset + pos_deltas[n]) + KV store (at pos_offset + n)
                const pt_addr = if (self.kv.paged) self.scratch.page_table.gpu_addr else dummy_addr;
                const max_pps: u32 = if (self.kv.paged) self.kv.max_pages_per_seq else 0;
                self.kernels.dispatchQkNormRopeKvStoreTree(
                    &self.ctx,
                    self.scratch.qkvg_buf.gpu_addr,
                    self.scratch.q_buf.gpu_addr,
                    kvl.k_data.gpu_addr,
                    kvl.v_data.gpu_addr,
                    k_sc_addr,
                    v_sc_addr,
                    pt_addr,
                    .{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .use_rope = use_rope_u32,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .max_pages_per_seq = max_pps,
                        .single_slot_id = slot_id,
                        .pos_deltas = tctx.pos_deltas,
                    },
                );
                self.ctx.barrier();

                const eff_kv = if (lw.is_full_attention) (pos_offset + B) else @min(pos_offset + B, constants.SLIDING_WINDOW);
                if (self.config.flash_decode_v2 and !self.config.precise_norms and B >= 2 and eff_kv >= 1024) {
                    const nax_splits: u32 = @intCast(@min(MAX_SPLITS, @max(@as(usize, 16), eff_kv / 128)));
                    var np = kernels_mod.KernelSet.FlashDecodeNaxParams{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .num_splits = nax_splits,
                        .max_pages_per_seq = max_pps,
                        .batched_pos = 0,
                        .use_tree_mask = 1,
                        .num_groups = 0,
                        .tree_masks = tctx.tree_masks,
                        .pos_deltas = tctx.pos_deltas,
                    };
                    var tok: u32 = 0;
                    while (tok < B_u32) {
                        const cnt: u32 = @min(8, B_u32 - tok);
                        const g: usize = np.num_groups;
                        np.grp_slot[g] = @intCast(slot_id);
                        np.grp_tok_start[g] = @intCast(tok);
                        np.grp_tok_cnt[g] = @intCast(cnt);
                        np.num_groups += 1;
                        tok += cnt;
                    }
                    self.kernels.dispatchFlashDecodeNax(
                        &self.ctx,
                        self.scratch.q_buf.gpu_addr,
                        kvl.k_data.gpu_addr,
                        kvl.v_data.gpu_addr,
                        k_sc_addr,
                        v_sc_addr,
                        self.scratch.qkvg_buf.gpu_addr,
                        self.scratch.attn_out.gpu_addr,
                        self.scratch.splitk_partial_o.gpu_addr,
                        self.scratch.splitk_partial_ml.gpu_addr,
                        pt_addr,
                        dummy_addr,
                        np,
                        LOCAL_QKVG_DIM,
                        gate_col_off,
                    );
                } else {
                    const num_splits: u32 = if (eff_kv >= 512)
                        @intCast(@min(MAX_SPLITS, @max(@as(usize, 4), eff_kv / 256)))
                    else
                        1;
                    self.kernels.dispatchFlashDecodeV2Ex(
                        &self.ctx,
                        self.scratch.q_buf.gpu_addr,
                        kvl.k_data.gpu_addr,
                        kvl.v_data.gpu_addr,
                        k_sc_addr,
                        v_sc_addr,
                        self.scratch.qkvg_buf.gpu_addr,
                        self.scratch.attn_out.gpu_addr,
                        self.scratch.splitk_partial_o.gpu_addr,
                        self.scratch.splitk_partial_ml.gpu_addr,
                        pt_addr,
                        dummy_addr,
                        dummy_addr,
                        .{
                            .B = B_u32,
                            .HQ = LOCAL_Q_HEADS,
                            .HK = LOCAL_KV_HEADS,
                            .pos_offset = pos_u32,
                            .kv_capacity = kvl.capacity,
                            .is_sliding = is_sliding_u32,
                            .kv_mode = kv_mode_u32,
                            .num_splits = num_splits,
                            .gate_row_stride = LOCAL_QKVG_DIM,
                            .gate_col_offset = gate_col_off,
                            .max_pages_per_seq = max_pps,
                            .single_slot_id = slot_id,
                            .batched_pos = 0,
                            .use_tree_mask = 1,
                            .tree_masks = tctx.tree_masks,
                            .pos_deltas = tctx.pos_deltas,
                        },
                        false,
                    );
                }
            } else if (self.kv.paged) {
                const qk_pg_params = kernels_mod.QkNormRopePagedParams{
                    .B = B_u32,
                    .HQ = LOCAL_Q_HEADS,
                    .HK = LOCAL_KV_HEADS,
                    .pos_offset = pos_u32,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                    .max_pages_per_seq = self.kv.max_pages_per_seq,
                    .single_slot_id = slot_id,
                    .batched_pos = if (batched_decode) 1 else 0,
                };
                self.kernels.dispatchQkNormRopeKvStorePaged(
                    &self.ctx,
                    self.scratch.qkvg_buf.gpu_addr,
                    self.scratch.q_buf.gpu_addr,
                    kvl.k_data.gpu_addr,
                    kvl.v_data.gpu_addr,
                    k_sc_addr,
                    v_sc_addr,
                    self.scratch.page_table.gpu_addr,
                    self.scratch.seq_slots.gpu_addr,
                    self.scratch.seq_pos.gpu_addr,
                    qk_pg_params,
                );
                self.ctx.barrier();

                if (!batched_decode and B > 8) {
                    const fp_pg_params = kernels_mod.FlashPrefillPagedParams{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .gate_row_stride = LOCAL_QKVG_DIM,
                        .gate_col_offset = gate_col_off,
                        .max_pages_per_seq = self.kv.max_pages_per_seq,
                        .slot_id = slot_id,
                    };
                    if (self.config.flash_prefill_v4 and kv_mode_u32 == 0) {
                        self.kernels.dispatchFlashPrefillGqaGatePagedV4(&self.ctx, self.scratch.q_buf.gpu_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.attn_out.gpu_addr, self.scratch.page_table.gpu_addr, fp_pg_params);
                    } else if (self.config.prefill_v5) {
                        self.kernels.dispatchFlashPrefillGqaGatePagedV3(&self.ctx, self.scratch.q_buf.gpu_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.attn_out.gpu_addr, self.scratch.page_table.gpu_addr, fp_pg_params);
                    } else {
                        self.kernels.dispatchFlashPrefillGqaGatePaged(&self.ctx, self.scratch.q_buf.gpu_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.attn_out.gpu_addr, self.scratch.page_table.gpu_addr, fp_pg_params);
                    }
                } else {
                    const eff_kv = if (lw.is_full_attention) batched_max_kv else @min(batched_max_kv, constants.SLIDING_WINDOW);
                    const num_splits: u32 = if (eff_kv >= 512)
                        @intCast(@min(MAX_SPLITS, @max(@as(usize, 4), eff_kv / 256)))
                    else
                        1;
                    const fd_pg_params = kernels_mod.FlashDecodePagedParams{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .num_splits = num_splits,
                        .gate_row_stride = LOCAL_QKVG_DIM,
                        .gate_col_offset = gate_col_off,
                        .max_pages_per_seq = self.kv.max_pages_per_seq,
                        .single_slot_id = slot_id,
                        .batched_pos = if (batched_decode) 1 else 0,
                    };
                    if (self.config.flash_decode_v2 and !self.config.precise_norms and B >= 2 and eff_kv >= 1024) {
                        const nax_splits: u32 = @intCast(@min(MAX_SPLITS, @max(@as(usize, 16), eff_kv / 128)));
                        var np = kernels_mod.KernelSet.FlashDecodeNaxParams{
                            .B = B_u32,
                            .HQ = LOCAL_Q_HEADS,
                            .HK = LOCAL_KV_HEADS,
                            .pos_offset = pos_u32,
                            .kv_capacity = kvl.capacity,
                            .is_sliding = is_sliding_u32,
                            .kv_mode = kv_mode_u32,
                            .num_splits = nax_splits,
                            .max_pages_per_seq = self.kv.max_pages_per_seq,
                            .batched_pos = if (batched_decode) 1 else 0,
                            .use_tree_mask = 0,
                            .num_groups = 0,
                        };
                        if (batched_decode) {
                            const slots_s = self.scratch.seq_slots.asConstSlice(u32)[0..B];
                            var b_i: usize = 0;
                            while (b_i < B) {
                                const cur_s = slots_s[b_i];
                                var cnt: usize = 1;
                                while (b_i + cnt < B and cnt < 8 and slots_s[b_i + cnt] == cur_s) : (cnt += 1) {}
                                const g: usize = np.num_groups;
                                np.grp_slot[g] = @intCast(cur_s);
                                np.grp_tok_start[g] = @intCast(b_i);
                                np.grp_tok_cnt[g] = @intCast(cnt);
                                np.num_groups += 1;
                                b_i += cnt;
                            }
                        } else {
                            var tok: u32 = 0;
                            while (tok < B_u32) {
                                const cnt: u32 = @min(8, B_u32 - tok);
                                const g: usize = np.num_groups;
                                np.grp_slot[g] = @intCast(slot_id);
                                np.grp_tok_start[g] = @intCast(tok);
                                np.grp_tok_cnt[g] = @intCast(cnt);
                                np.num_groups += 1;
                                tok += cnt;
                            }
                        }
                        self.kernels.dispatchFlashDecodeNax(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            self.scratch.page_table.gpu_addr,
                            self.scratch.seq_pos.gpu_addr,
                            np,
                            LOCAL_QKVG_DIM,
                            gate_col_off,
                        );
                    } else if (self.config.flash_decode_v2) {
                        self.kernels.dispatchFlashDecodeV2Ex(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            self.scratch.page_table.gpu_addr,
                            self.scratch.seq_slots.gpu_addr,
                            self.scratch.seq_pos.gpu_addr,
                            .{
                                .B = B_u32,
                                .HQ = LOCAL_Q_HEADS,
                                .HK = LOCAL_KV_HEADS,
                                .pos_offset = pos_u32,
                                .kv_capacity = kvl.capacity,
                                .is_sliding = is_sliding_u32,
                                .kv_mode = kv_mode_u32,
                                .num_splits = num_splits,
                                .gate_row_stride = LOCAL_QKVG_DIM,
                                .gate_col_offset = gate_col_off,
                                .max_pages_per_seq = self.kv.max_pages_per_seq,
                                .single_slot_id = slot_id,
                                .batched_pos = if (batched_decode) 1 else 0,
                            },
                            false,
                        );
                    } else {
                        self.kernels.dispatchFlashDecodeGqaGatePaged(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            self.scratch.page_table.gpu_addr,
                            self.scratch.seq_slots.gpu_addr,
                            self.scratch.seq_pos.gpu_addr,
                            fd_pg_params,
                        );
                    }
                }
            } else {
                const qk_params = kernels_mod.QkNormRopeParams{
                    .B = B_u32,
                    .HQ = LOCAL_Q_HEADS,
                    .HK = LOCAL_KV_HEADS,
                    .pos_offset = pos_u32,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                };
                if (lt) |t| {
                    t.at_qk_rope.setAddr(6, self.ctx.pushConstants(kernels_mod.QkNormRopeParams, &qk_params));
                    self.ctx.setPipeline(self.kernels.qk_norm_rope_kv_store);
                    self.ctx.setArgTable(t.at_qk_rope);
                    const total_heads = B_u32 * (LOCAL_Q_HEADS + 2 * LOCAL_KV_HEADS);
                    self.ctx.dispatchTg((total_heads + 7) / 8, 1, 1, 256, 1, 1);
                } else {
                    self.kernels.dispatchQkNormRopeKvStore(
                        &self.ctx,
                        self.scratch.qkvg_buf.gpu_addr,
                        self.scratch.q_buf.gpu_addr,
                        kvl.k_data.gpu_addr,
                        kvl.v_data.gpu_addr,
                        k_sc_addr,
                        v_sc_addr,
                        qk_params,
                    );
                }
                self.ctx.barrier();

                if (B > 8) {
                    const fp_params = kernels_mod.FlashPrefillParams{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .gate_row_stride = LOCAL_QKVG_DIM,
                        .gate_col_offset = gate_col_off,
                    };
                    if (lt) |t| {
                        t.at_flash_dec.setAddr(7, self.ctx.pushConstants(kernels_mod.FlashPrefillParams, &fp_params));
                        if (self.config.flash_prefill_v2) {
                            self.ctx.setPipeline(self.kernels.flash_prefill_gqa_gate_v2);
                            self.ctx.setArgTable(t.at_flash_dec);
                            self.ctx.dispatchTg((B_u32 + 63) / 64, LOCAL_Q_HEADS, 1, self.kernels.nax_simd_width * 4, 1, 1);
                        } else {
                            self.ctx.setPipeline(self.kernels.flash_prefill_gqa_gate);
                            self.ctx.setArgTable(t.at_flash_dec);
                            self.ctx.dispatchTg((B_u32 + 31) / 32, LOCAL_Q_HEADS, 1, self.kernels.nax_simd_width * 4, 1, 1);
                        }
                    } else {
                        if (self.config.flash_prefill_v4 and kv_mode_u32 == 0) {
                            self.kernels.dispatchFlashPrefillGqaGateV4(&self.ctx, self.scratch.q_buf.gpu_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.attn_out.gpu_addr, fp_params);
                        } else if (self.config.prefill_v5) {
                            self.kernels.dispatchFlashPrefillGqaGateV3(&self.ctx, self.scratch.q_buf.gpu_addr, kvl.k_data.gpu_addr, kvl.v_data.gpu_addr, k_sc_addr, v_sc_addr, self.scratch.qkvg_buf.gpu_addr, self.scratch.attn_out.gpu_addr, fp_params);
                        } else if (self.config.flash_prefill_v2) {
                            self.kernels.dispatchFlashPrefillGqaGateV2(
                                &self.ctx,
                                self.scratch.q_buf.gpu_addr,
                                kvl.k_data.gpu_addr,
                                kvl.v_data.gpu_addr,
                                k_sc_addr,
                                v_sc_addr,
                                self.scratch.qkvg_buf.gpu_addr,
                                self.scratch.attn_out.gpu_addr,
                                fp_params,
                            );
                        } else {
                            self.kernels.dispatchFlashPrefillGqaGate(
                                &self.ctx,
                                self.scratch.q_buf.gpu_addr,
                                kvl.k_data.gpu_addr,
                                kvl.v_data.gpu_addr,
                                k_sc_addr,
                                v_sc_addr,
                                self.scratch.qkvg_buf.gpu_addr,
                                self.scratch.attn_out.gpu_addr,
                                fp_params,
                            );
                        }
                    }
                } else {
                    const eff_kv = if (lw.is_full_attention) (pos_offset + B) else @min(pos_offset + B, constants.SLIDING_WINDOW);
                    const num_splits: u32 = if (eff_kv >= 512)
                        @intCast(@min(MAX_SPLITS, @max(@as(usize, 4), eff_kv / 256)))
                    else
                        1;
                    const fd_params = kernels_mod.FlashDecodeParams{
                        .B = B_u32,
                        .HQ = LOCAL_Q_HEADS,
                        .HK = LOCAL_KV_HEADS,
                        .pos_offset = pos_u32,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .num_splits = num_splits,
                        .gate_row_stride = LOCAL_QKVG_DIM,
                        .gate_col_offset = gate_col_off,
                    };
                    if (self.config.flash_decode_v2 and !self.config.precise_norms and B >= 2 and eff_kv >= 1024) {
                        const nax_splits: u32 = @intCast(@min(MAX_SPLITS, @max(@as(usize, 16), eff_kv / 128)));
                        var np = kernels_mod.KernelSet.FlashDecodeNaxParams{
                            .B = B_u32,
                            .HQ = LOCAL_Q_HEADS,
                            .HK = LOCAL_KV_HEADS,
                            .pos_offset = pos_u32,
                            .kv_capacity = kvl.capacity,
                            .is_sliding = is_sliding_u32,
                            .kv_mode = kv_mode_u32,
                            .num_splits = nax_splits,
                            .max_pages_per_seq = 0,
                            .batched_pos = 0,
                            .use_tree_mask = 0,
                            .num_groups = 1,
                        };
                        np.grp_slot[0] = 0;
                        np.grp_tok_start[0] = 0;
                        np.grp_tok_cnt[0] = @intCast(B_u32);
                        self.kernels.dispatchFlashDecodeNax(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            dummy_addr,
                            dummy_addr,
                            np,
                            LOCAL_QKVG_DIM,
                            gate_col_off,
                        );
                    } else if (self.config.flash_decode_v2) {
                        self.kernels.dispatchFlashDecodeV2Ex(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            dummy_addr,
                            dummy_addr,
                            dummy_addr,
                            .{
                                .B = B_u32,
                                .HQ = LOCAL_Q_HEADS,
                                .HK = LOCAL_KV_HEADS,
                                .pos_offset = pos_u32,
                                .kv_capacity = kvl.capacity,
                                .is_sliding = is_sliding_u32,
                                .kv_mode = kv_mode_u32,
                                .num_splits = num_splits,
                                .gate_row_stride = LOCAL_QKVG_DIM,
                                .gate_col_offset = gate_col_off,
                                .max_pages_per_seq = 0,
                            },
                            false,
                        );
                    } else if (lt) |t| {
                        const p_addr = self.ctx.pushConstants(kernels_mod.FlashDecodeParams, &fd_params);
                        if (num_splits <= 1) {
                            t.at_flash_dec.setAddr(7, p_addr);
                            self.ctx.setPipeline(self.kernels.flash_decode_gqa_gate);
                            self.ctx.setArgTable(t.at_flash_dec);
                            self.ctx.dispatchTg(LOCAL_KV_HEADS, B_u32, 1, 256, 1, 1);
                        } else {
                            t.at_flash_splitk.setAddr(7, p_addr);
                            self.ctx.setPipeline(self.kernels.flash_decode_splitk);
                            self.ctx.setArgTable(t.at_flash_splitk);
                            self.ctx.dispatchTg(num_splits, LOCAL_KV_HEADS, B_u32, 256, 1, 1);
                            self.ctx.barrier();
                            const red_at = self.layer_arg_bank.?.at_flash_reduce;
                            red_at.setAddr(4, p_addr);
                            self.ctx.setPipeline(self.kernels.flash_decode_reduce_gate);
                            self.ctx.setArgTable(red_at);
                            self.ctx.dispatchTg((B_u32 * LOCAL_Q_HEADS + 7) / 8, 1, 1, 256, 1, 1);
                        }
                    } else {
                        self.kernels.dispatchFlashDecodeGqaGate(
                            &self.ctx,
                            self.scratch.q_buf.gpu_addr,
                            kvl.k_data.gpu_addr,
                            kvl.v_data.gpu_addr,
                            k_sc_addr,
                            v_sc_addr,
                            self.scratch.qkvg_buf.gpu_addr,
                            self.scratch.attn_out.gpu_addr,
                            self.scratch.splitk_partial_o.gpu_addr,
                            self.scratch.splitk_partial_ml.gpu_addr,
                            fd_params,
                        );
                    }
                }
            }
            self.ctx.barrier();

            // Move 37 R2: keep B < 3584 in single-pass (avoids reading 195 GiB NVFP4 experts twice!)
            const use_prefill_overlap = !ep_on and self.config.prefill_v3 and self.rdma != null and B >= 3584 and (B % 2 == 0) and !batched_decode and lt == null and lw.o_proj.format != .fp8;
            if (use_prefill_overlap) {
                // Phase 7 Lever P7-L5: Double-buffered 2-micro-batch async GPU/RDMA overlap!
                // Splits o_proj + MoE + Post-Expert into two disjoint page-aligned halves [0..B0) & [B0..B),
                // hiding both o_proj (32 MiB) and moe_down (128 MiB) RDMA AllReduces behind live GPU compute!
                // Rotates `self.kernels.at_ring[4]` on each async cmdBegin so in-flight CBs never share an ArgTable!
                const B0: usize = B / 2;
                const B0_u32: u32 = @intCast(B0);
                const r = &(self.rdma.?);
                const has_next = (l + 1 < num_layers);
                const next_norm_addr = if (has_next) self.weights.layers[l + 1].input_layernorm.gpu_addr else dummy_addr;
                const ffn_flags: u32 = 1 | (if (has_next) @as(u32, 2) else @as(u32, 0));

                const attn_off1: u64 = @as(u64, B0) * LOCAL_Q_DIM * 2;
                const br_off1: u64 = @as(u64, B0) * constants.HIDDEN_SIZE * 2;
                const h_off1: u64 = @as(u64, B0) * constants.HIDDEN_SIZE * 4;
                const norm_off1: u64 = br_off1;
                const rlog_off1: u64 = @as(u64, B0) * constants.NUM_EXPERTS * 4;
                const ind_off1: u64 = @as(u64, B0) * constants.TOP_K * 4;
                const ew_off1: u64 = ind_off1;
                const pre_off1: u64 = @as(u64, B0) * constants.MOE_HIDDEN_SIZE * 2;
                const mid_off1: u64 = @as(u64, B0) * constants.TOP_K * LOCAL_MOE_INTER * 2;
                const dn_off1: u64 = @as(u64, B0) * constants.TOP_K * constants.MOE_HIDDEN_SIZE * 2;
                const br_elems0 = B0 * constants.HIDDEN_SIZE;
                const dn_elems0 = B0 * constants.TOP_K * constants.MOE_HIDDEN_SIZE;

                // 1. Finish Attention + o_proj(mb0) and wait so attn_out[0..B] & branch_buf[0..mb0] are 100% finalized
                //    (Metal 4 MTL4CommandQueue can overlap concurrent CBs, so keeping <=1 CB in flight is 100% race-free!)
                self.dispatchLinear(&lw.o_proj, self.scratch.attn_out.gpu_addr, self.scratch.branch_buf.gpu_addr, B0_u32);
                self.ctx.encEnd();
                try self.ctx.submitAndWaitFast();

                // 2. o_proj(mb1) -> submitAsync -> t1 (overlaps 100% with RDMA AllReduce o_proj(mb0)!)
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.dispatchLinear(&lw.o_proj, self.scratch.attn_out.gpu_addr + attn_off1, self.scratch.branch_buf.gpu_addr + br_off1, B0_u32);
                self.ctx.encEnd();
                const t1 = self.ctx.submitAsync();

                // 3. RDMA AllReduce o_proj(mb0) overlaps with t1 GPU, then wait t1!
                const br_ptr = self.scratch.branch_buf.asSlice(u16).ptr;
                try r.allReduceSumBf16(br_ptr, br_ptr, br_elems0);
                try self.ctx.waitTicket(t1);

                // 4. Encode Segment B (Attn-NAN + Router + PreExp + MoE) for mb0 -> submitAsync -> t2
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, dummy_addr, lw.pre_feedforward_layernorm.gpu_addr, h_alt.gpu_addr, self.scratch.norm_buf.gpu_addr, .{ .B = B0_u32, .D = H_u32, .flags = 2 });
                self.ctx.barrier();
                self.kernels.dispatchRouterGemvF32(&self.ctx, self.scratch.norm_buf.gpu_addr, lw.router_weight.gpu_addr, self.scratch.router_logits.gpu_addr, B0_u32, @intCast(constants.NUM_EXPERTS), H_u32);
                self.dispatchLinear(&lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr, self.scratch.moe_pre_raw.gpu_addr, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchExpertRouting(&self.ctx, self.scratch.router_logits.gpu_addr, lw.router_bias.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.expert_weights.gpu_addr, .{ .B = B0_u32 });
                self.kernels.dispatchRmsNormBf16(&self.ctx, self.scratch.moe_pre_raw.gpu_addr, lw.pre_expert_norm.gpu_addr, self.scratch.moe_pre_norm.gpu_addr, B0_u32, MH_u32, constants.RMS_NORM_EPS);
                self.ctx.barrier();
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.moe_mid.gpu_addr, self.scratch.moe_down.gpu_addr, B0, B0_u32, MH_u32);
                if (ep_on) {
                    self.ctx.barrier();
                    self.kernels.dispatchPostExpertNormCombineEp(&self.ctx, self.scratch.moe_down.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr, .{ .B = B0_u32, .rank = self.config.rank });
                }
                self.ctx.encEnd();
                const t2 = self.ctx.submitAsync();

                // 5. RDMA AllReduce o_proj(mb1) overlaps 100% with t2 MoE(mb0) GPU!
                try r.allReduceSumBf16(br_ptr + br_elems0, br_ptr + br_elems0, br_elems0);
                try self.ctx.waitTicket(t2);

                // 6. Encode Segment B for mb1 -> submitAsync -> t3
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr + br_off1, h_cur.gpu_addr + h_off1, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, dummy_addr, lw.pre_feedforward_layernorm.gpu_addr, h_alt.gpu_addr + h_off1, self.scratch.norm_buf.gpu_addr + norm_off1, .{ .B = B0_u32, .D = H_u32, .flags = 2 });
                self.ctx.barrier();
                self.kernels.dispatchRouterGemvF32(&self.ctx, self.scratch.norm_buf.gpu_addr + norm_off1, lw.router_weight.gpu_addr, self.scratch.router_logits.gpu_addr + rlog_off1, B0_u32, @intCast(constants.NUM_EXPERTS), H_u32);
                self.dispatchLinear(&lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr + norm_off1, self.scratch.moe_pre_raw.gpu_addr + pre_off1, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchExpertRouting(&self.ctx, self.scratch.router_logits.gpu_addr + rlog_off1, lw.router_bias.gpu_addr, self.scratch.expert_inds.gpu_addr + ind_off1, self.scratch.expert_weights.gpu_addr + ew_off1, .{ .B = B0_u32 });
                self.kernels.dispatchRmsNormBf16(&self.ctx, self.scratch.moe_pre_raw.gpu_addr + pre_off1, lw.pre_expert_norm.gpu_addr, self.scratch.moe_pre_norm.gpu_addr + pre_off1, B0_u32, MH_u32, constants.RMS_NORM_EPS);
                self.ctx.barrier();
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr + pre_off1, self.scratch.expert_inds.gpu_addr + ind_off1, self.scratch.moe_mid.gpu_addr + mid_off1, self.scratch.moe_down.gpu_addr + dn_off1, B0, B0_u32, MH_u32);
                self.ctx.encEnd();
                const t3 = self.ctx.submitAsync();

                // 7. RDMA AllReduce moe_down(mb0) (64 MiB) overlaps 100% with t3 MoE(mb1) GPU!
                const dn_ptr = self.scratch.moe_down.asSlice(u16).ptr;
                try r.allReduceSumBf16(dn_ptr, dn_ptr, dn_elems0);
                try self.ctx.waitTicket(t3);
                std.mem.swap(GpuSlice, &h_cur, &h_alt);

                // 8. Encode Segment C (PostCombine + PostExp + FFN-NAN) for mb0 -> submitAsync -> t4
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                if (!ep_on) {
                    self.kernels.dispatchPostExpertNormCombine(&self.ctx, self.scratch.moe_down.gpu_addr, self.scratch.expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr, .{ .B = B0_u32 });
                    self.ctx.barrier();
                }
                self.dispatchLinear(&lw.post_expert_proj, self.scratch.moe_combined.gpu_addr, self.scratch.branch_buf.gpu_addr, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr, h_cur.gpu_addr, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, next_norm_addr, h_alt.gpu_addr, self.scratch.norm_buf.gpu_addr, .{ .B = B0_u32, .D = H_u32, .flags = ffn_flags });
                self.ctx.encEnd();
                const t4 = self.ctx.submitAsync();

                // 9. RDMA AllReduce moe_down(mb1) (64 MiB) overlaps with t4 PostExp(mb0) GPU!
                try r.allReduceSumBf16(dn_ptr + dn_elems0, dn_ptr + dn_elems0, dn_elems0);
                try self.ctx.waitTicket(t4);

                // 10. Encode Segment C for mb1 (leaves CB open to fuse into next layer's Attention!)
                self.kernels.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchPostExpertNormCombine(&self.ctx, self.scratch.moe_down.gpu_addr + dn_off1, self.scratch.expert_weights.gpu_addr + ew_off1, lw.post_expert_norm.gpu_addr, self.scratch.moe_combined.gpu_addr + pre_off1, .{ .B = B0_u32 });
                self.ctx.barrier();
                self.dispatchLinear(&lw.post_expert_proj, self.scratch.moe_combined.gpu_addr + pre_off1, self.scratch.branch_buf.gpu_addr + br_off1, B0_u32);
                self.ctx.barrier();
                self.kernels.dispatchNormAddNorm(&self.ctx, self.scratch.branch_buf.gpu_addr + br_off1, h_cur.gpu_addr + h_off1, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, next_norm_addr, h_alt.gpu_addr + h_off1, self.scratch.norm_buf.gpu_addr + norm_off1, .{ .B = B0_u32, .D = H_u32, .flags = ffn_flags });
                std.mem.swap(GpuSlice, &h_cur, &h_alt);

                if ((flags & CtrlFlags.CAPTURE_TAPS) != 0) {
                    if (self.spec) |*sp| {
                        if (sp.tapSlotForLayer(l)) |slot| {
                            if (sp.dk) |*dk| {
                                self.ctx.barrier();
                                const n_tap: usize = @min(B, sp.max_ctx_batch);
                                const tap_off_bytes: u64 = @as(u64, B - n_tap) * constants.HIDDEN_SIZE * 4;
                                dk.dispatchTapCopy(&self.ctx, h_cur.gpu_addr + tap_off_bytes, sp.tap_buf.gpu_addr, @intCast(n_tap), slot);
                            }
                        }
                    }
                }
                if (self.tap_layer_mask != 0 and ((self.tap_layer_mask >> @intCast(l)) & 1) != 0) {
                    if (self.tap_callback) |cb| {
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        cb(self.tap_callback_ctx, l, h_cur, B);
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                    }
                }
                self.ctx.barrier();
                continue;
            }

            const o_dst_addr = step_o_dst;
            if (lt) |t| {
                self.dispatchLinearStatic(t.at_o_proj, &lw.o_proj, self.scratch.attn_out.gpu_addr, o_dst_addr, B_u32);
            } else {
                self.dispatchLinear(&lw.o_proj, self.scratch.attn_out.gpu_addr, o_dst_addr, B_u32);
            }

            // End CmdBuf & AllReduce Attention output across TP=2
            self.ctx.encEnd();
            if (prof_on) {
                const now = nowNs();
                prof.enc_ns += now - t_seg;
                t_seg = now;
            }
            try self.ctx.submitAndWaitFast();
            if (prof_on) {
                const now = nowNs();
                prof.attn_gpu_ns += now - t_seg;
                t_seg = now;
            }

            if (self.rdma) |*r| {
                const o_in_ptr: [*]const u16 = if (use_zc_o)
                    @ptrCast(@alignCast(self.zc_send.?.contents()))
                else
                    self.scratch.branch_buf.asConstSlice(u16).ptr;
                const o_out_ptr: [*]u16 = self.scratch.branch_buf.asSlice(u16).ptr;
                if (use_stream_pp) {
                    try r.streamAllReduceSumBf16(0, o_in_ptr, o_out_ptr, B * constants.HIDDEN_SIZE);
                    if (l + 1 < num_layers) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(o_in_ptr, o_out_ptr, B * constants.HIDDEN_SIZE);
                }
            }
            if (prof_on) {
                const now = nowNs();
                prof.attn_rdma_ns += now - t_seg;
                t_seg = now;
            }

            // --- Segment B: Attn Residual + Pre-FFN Norm + Router + Pre-Expert + MoE Experts ---
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();

            // norm_add_norm: post_weight = None (flags=2: HAS_NEXT_NORM only)
            const attn_nan_p = kernels_mod.NormAddNormParams{ .B = B_u32, .D = H_u32, .flags = 2 };
            if (lt) |t| {
                t.at_attn_nan.setAddr(8, self.ctx.pushConstants(kernels_mod.NormAddNormParams, &attn_nan_p));
                self.ctx.setPipeline(self.kernels.norm_add_norm);
                self.ctx.setArgTable(t.at_attn_nan);
                self.ctx.dispatchTg(B_u32, 1, 1, 1024, 1, 1);
            } else {
                self.kernels.dispatchNormAddNorm(
                    &self.ctx,
                    self.scratch.branch_buf.gpu_addr,
                    h_cur.gpu_addr,
                    lw.add_attn_alpha.gpu_addr,
                    lw.add_attn_beta.gpu_addr,
                    dummy_addr,
                    lw.pre_feedforward_layernorm.gpu_addr,
                    h_alt.gpu_addr,
                    self.scratch.norm_buf.gpu_addr,
                    attn_nan_p,
                );
            }
            std.mem.swap(GpuSlice, &h_cur, &h_alt);
            self.ctx.barrier();

            // Router logits + Pre-expert projection (both read norm_buf independently!)
            if (lt) |t| {
                const rp = kernels_mod.RouterGemvParams{ .B = B_u32, .E = @intCast(constants.NUM_EXPERTS), .K = H_u32 };
                t.at_router.setAddr(3, self.ctx.pushConstants(kernels_mod.RouterGemvParams, &rp));
                if (B_u32 == 1) {
                    self.ctx.setPipeline(self.kernels.router_gemv_f32_b1);
                    self.ctx.setArgTable(t.at_router);
                    self.ctx.dispatchTg(@intCast(constants.NUM_EXPERTS), 1, 1, 128, 1, 1);
                } else if (B_u32 <= 32) {
                    self.ctx.setPipeline(self.kernels.router_gemv_f32);
                    self.ctx.setArgTable(t.at_router);
                    self.ctx.dispatchTg(@intCast(constants.NUM_EXPERTS), (B_u32 + 7) / 8, 1, 128, 1, 1);
                } else {
                    self.ctx.setPipeline(self.kernels.router_gemm_f32_nax);
                    self.ctx.setArgTable(t.at_router);
                    self.ctx.dispatchTg((@as(u32, @intCast(constants.NUM_EXPERTS)) + 31) / 32, (B_u32 + 63) / 64, 1, self.kernels.nax_simd_width * 4, 1, 1);
                }
            } else {
                self.kernels.dispatchRouterGemvF32(
                    &self.ctx,
                    self.scratch.norm_buf.gpu_addr,
                    lw.router_weight.gpu_addr,
                    self.scratch.router_logits.gpu_addr,
                    B_u32,
                    @intCast(constants.NUM_EXPERTS),
                    H_u32,
                );
            }

            if (split_exp) {
                // Lever L2: each rank computes half [2048, 8192] into zc_send -> 4 KiB AllGather
                const half_mh: u32 = MH_u32 / 2;
                const pre_dst = self.zc_send.?.gpuAddr();
                self.dispatchLinearSlice(&lw.pre_expert_proj, self.config.rank * half_mh, half_mh, self.scratch.norm_buf.gpu_addr, pre_dst, 1);
                self.ctx.barrier();
                // Overlap expert_routing on GPU while we're in the same CB
                if (lt) |t| {
                    const erp = kernels_mod.ExpertRoutingParams{ .B = 1 };
                    t.at_routing.setAddr(4, self.ctx.pushConstants(kernels_mod.ExpertRoutingParams, &erp));
                    self.ctx.setPipeline(self.kernels.expert_routing);
                    self.ctx.setArgTable(t.at_routing);
                    self.ctx.dispatchTg(1, 1, 1, 256, 1, 1);
                } else {
                    self.kernels.dispatchExpertRouting(
                        &self.ctx,
                        self.scratch.router_logits.gpu_addr,
                        lw.router_bias.gpu_addr,
                        self.scratch.expert_inds.gpu_addr,
                        self.scratch.expert_weights.gpu_addr,
                        .{ .B = 1 },
                    );
                }
                self.ctx.encEnd();
                if (prof_on) {
                    const now = nowNs();
                    prof.enc_ns += now - t_seg;
                    t_seg = now;
                }
                try self.ctx.submitAndWaitFast();
                if (prof_on) {
                    const now = nowNs();
                    prof.moe_gpu_ns += now - t_seg;
                    t_seg = now;
                }
                try self.rdma.?.allGather(self.zc_send.?.contents(), self.scratch.moe_pre_raw.host_ptr, @as(usize, half_mh) * 2);
                if (prof_on) {
                    const now = nowNs();
                    prof.split_rdma_ns += now - t_seg;
                    t_seg = now;
                }

                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
            } else {
                if (lt) |t| {
                    self.dispatchLinearStatic(t.at_pre_exp, &lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr, self.scratch.moe_pre_raw.gpu_addr, B_u32);
                } else {
                    self.dispatchLinear(&lw.pre_expert_proj, self.scratch.norm_buf.gpu_addr, self.scratch.moe_pre_raw.gpu_addr, B_u32);
                }
                self.ctx.barrier();
                if (lt) |t| {
                    const erp = kernels_mod.ExpertRoutingParams{ .B = B_u32 };
                    t.at_routing.setAddr(4, self.ctx.pushConstants(kernels_mod.ExpertRoutingParams, &erp));
                    self.ctx.setPipeline(self.kernels.expert_routing);
                    self.ctx.setArgTable(t.at_routing);
                    self.ctx.dispatchTg((B_u32 + 7) / 8, 1, 1, 256, 1, 1);
                } else {
                    self.kernels.dispatchExpertRouting(
                        &self.ctx,
                        self.scratch.router_logits.gpu_addr,
                        lw.router_bias.gpu_addr,
                        self.scratch.expert_inds.gpu_addr,
                        self.scratch.expert_weights.gpu_addr,
                        .{ .B = B_u32 },
                    );
                }
            }

            if (lt) |t| {
                const rnp = kernels_mod.RmsNormParams{ .B = B_u32, .D = MH_u32, .eps = constants.RMS_NORM_EPS };
                t.at_pre_exp_norm.setAddr(3, self.ctx.pushConstants(kernels_mod.RmsNormParams, &rnp));
                self.ctx.setPipeline(self.kernels.rms_norm_bf16);
                self.ctx.setArgTable(t.at_pre_exp_norm);
                self.ctx.dispatchTg(B_u32, 1, 1, 1024, 1, 1);
            } else {
                self.kernels.dispatchRmsNormBf16(
                    &self.ctx,
                    self.scratch.moe_pre_raw.gpu_addr,
                    lw.pre_expert_norm.gpu_addr,
                    self.scratch.moe_pre_norm.gpu_addr,
                    B_u32,
                    MH_u32,
                    constants.RMS_NORM_EPS,
                );
            }
            self.ctx.barrier();

            // Routed Experts: Gate + Up + SwiGLU -> Down
            const moe_dst_addr = step_moe_dst;
            if (lt) |t| {
                self.dispatchLayerMoeStatic(t, &self.layer_arg_bank.?, lw, B, B_u32, MH_u32);
            } else if (ep_on) {
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.moe_mid.gpu_addr, self.scratch.moe_down.gpu_addr, B, B_u32, MH_u32);
                self.ctx.barrier();
                const ep_comb_dst = if (use_stream_pp) self.zc_send_1.?.gpuAddr() else if (use_zc_moe) self.zc_send.?.gpuAddr() else self.scratch.moe_combined.gpu_addr;
                self.kernels.dispatchPostExpertNormCombineEp(&self.ctx, self.scratch.moe_down.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.expert_weights.gpu_addr, lw.post_expert_norm.gpu_addr, ep_comb_dst, .{ .B = B_u32, .rank = self.config.rank });
            } else {
                self.dispatchLayerMoeDynamic(lw, self.scratch.moe_pre_norm.gpu_addr, self.scratch.expert_inds.gpu_addr, self.scratch.moe_mid.gpu_addr, moe_dst_addr, B, B_u32, MH_u32);
            }

            // End CmdBuf & AllReduce expert outputs ([B, 4096] in EP=2 vs [B, 8, 4096] in TP=2 -> 8x less RDMA!)
            self.ctx.encEnd();
            if (prof_on) {
                const now = nowNs();
                prof.enc_ns += now - t_seg;
                t_seg = now;
            }
            try self.ctx.submitAndWaitFast();
            if (prof_on) {
                const now = nowNs();
                prof.moe_gpu_ns += now - t_seg;
                t_seg = now;
            }

            if (self.rdma) |*r| {
                const m_in_ptr: [*]const u16 = if (use_stream_pp)
                    @ptrCast(@alignCast(self.zc_send_1.?.contents()))
                else if (use_zc_moe)
                    @ptrCast(@alignCast(self.zc_send.?.contents()))
                else if (ep_on)
                    self.scratch.moe_combined.asConstSlice(u16).ptr
                else
                    self.scratch.moe_down.asConstSlice(u16).ptr;
                const m_out_ptr: [*]u16 = if (ep_on)
                    self.scratch.moe_combined.asSlice(u16).ptr
                else
                    self.scratch.moe_down.asSlice(u16).ptr;
                if (use_stream_pp) {
                    try r.streamAllReduceSumBf16(1, m_in_ptr, m_out_ptr, moe_rdma_elems);
                    if (l + 1 < num_layers) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(m_in_ptr, m_out_ptr, moe_rdma_elems);
                }
            }
            if (prof_on) {
                const now = nowNs();
                prof.moe_rdma_ns += now - t_seg;
                t_seg = now;
            }

            // --- Segment C: Post-Expert Combine + Post-Expert Proj + FFN Residual (+ fused next-layer Attn!) ---
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();

            if (!ep_on) {
                const pc_p = kernels_mod.PostExpertCombineParams{ .B = B_u32 };
                if (lt) |t| {
                    t.at_post_combine.setAddr(4, self.ctx.pushConstants(kernels_mod.PostExpertCombineParams, &pc_p));
                    self.ctx.setPipeline(self.kernels.post_expert_norm_combine);
                    self.ctx.setArgTable(t.at_post_combine);
                    self.ctx.dispatchTg(B_u32, 1, 1, 1024, 1, 1);
                } else {
                    self.kernels.dispatchPostExpertNormCombine(
                        &self.ctx,
                        self.scratch.moe_down.gpu_addr,
                        self.scratch.expert_weights.gpu_addr,
                        lw.post_expert_norm.gpu_addr,
                        self.scratch.moe_combined.gpu_addr,
                        pc_p,
                    );
                }
                self.ctx.barrier();
            }

            if (split_exp) {
                const half_h: u32 = H_u32 / 2;
                self.dispatchLinearSlice(&lw.post_expert_proj, self.config.rank * half_h, half_h, self.scratch.moe_combined.gpu_addr, self.zc_send.?.gpuAddr(), 1);
                self.ctx.encEnd();
                if (prof_on) {
                    const now = nowNs();
                    prof.enc_ns += now - t_seg;
                    t_seg = now;
                }
                try self.ctx.submitAndWaitFast();
                if (prof_on) {
                    const now = nowNs();
                    prof.attn_gpu_ns += now - t_seg;
                    t_seg = now;
                }
                try self.rdma.?.allGather(self.zc_send.?.contents(), self.scratch.branch_buf.host_ptr, @as(usize, half_h) * 2);
                if (prof_on) {
                    const now = nowNs();
                    prof.split_rdma_ns += now - t_seg;
                    t_seg = now;
                }

                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
            } else {
                if (lt) |t| {
                    self.dispatchLinearStatic(t.at_post_exp, &lw.post_expert_proj, self.scratch.moe_combined.gpu_addr, self.scratch.branch_buf.gpu_addr, B_u32);
                } else {
                    self.dispatchLinear(&lw.post_expert_proj, self.scratch.moe_combined.gpu_addr, self.scratch.branch_buf.gpu_addr, B_u32);
                }
                self.ctx.barrier();
            }

            const has_next = (l + 1 < num_layers);
            const next_norm_addr = if (has_next) self.weights.layers[l + 1].input_layernorm.gpu_addr else dummy_addr;
            // FFN residual: POST_SCALE=1 always; HAS_NEXT_NORM=2 for l < 61
            const ffn_flags: u32 = 1 | (if (has_next) @as(u32, 2) else @as(u32, 0));

            const ffn_nan_p = kernels_mod.NormAddNormParams{ .B = B_u32, .D = H_u32, .flags = ffn_flags };
            if (lt) |t| {
                t.at_ffn_nan.setAddr(8, self.ctx.pushConstants(kernels_mod.NormAddNormParams, &ffn_nan_p));
                self.ctx.setPipeline(self.kernels.norm_add_norm);
                self.ctx.setArgTable(t.at_ffn_nan);
                self.ctx.dispatchTg(B_u32, 1, 1, 1024, 1, 1);
            } else {
                self.kernels.dispatchNormAddNorm(
                    &self.ctx,
                    self.scratch.branch_buf.gpu_addr,
                    h_cur.gpu_addr,
                    lw.add_ffn_alpha.gpu_addr,
                    lw.add_ffn_beta.gpu_addr,
                    lw.post_feedforward_layernorm.gpu_addr,
                    next_norm_addr,
                    h_alt.gpu_addr,
                    self.scratch.norm_buf.gpu_addr,
                    ffn_nan_p,
                );
            }
            std.mem.swap(GpuSlice, &h_cur, &h_alt);

            // Optional zero-sync in-CB hidden-state tap (Phase 4 L5: DFlash2 / DSpark)
            if ((flags & CtrlFlags.CAPTURE_TAPS) != 0) {
                if (self.spec) |*sp| {
                    if (sp.tapSlotForLayer(l)) |slot| {
                        if (sp.dk) |*dk| {
                            self.ctx.barrier();
                            const n_tap: usize = @min(B, sp.max_ctx_batch);
                            const tap_off_bytes: u64 = @as(u64, B - n_tap) * constants.HIDDEN_SIZE * 4;
                            dk.dispatchTapCopy(&self.ctx, h_cur.gpu_addr + tap_off_bytes, sp.tap_buf.gpu_addr, @intCast(n_tap), slot);
                        }
                    }
                }
            }
            if (self.tap_layer_mask != 0 and ((self.tap_layer_mask >> @intCast(l)) & 1) != 0) {
                if (self.tap_callback) |cb| {
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                    cb(self.tap_callback_ctx, l, h_cur, B);
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                }
            }

            // Fuse directly into next layer's Attention (or final norm + LM head) with just a GPU barrier!
            self.ctx.barrier();
        }
        }

        // --------------------------------------------------------------------
        // Final RMSNorm + Sharded LM Head + Local Top-64 Reduction
        // --------------------------------------------------------------------
        if ((flags & CtrlFlags.COMPUTE_LOGITS) != 0) {
            const n_log: usize = @min(@max(logits_count, 1), @min(B, MAX_LOGITS_B));
            const start_tok: usize = B - n_log;
            const h_tail_addr = h_cur.gpu_addr + @as(u64, start_tok * constants.HIDDEN_SIZE * 4);

            self.kernels.dispatchRmsNormF32ToBf16(
                &self.ctx,
                h_tail_addr,
                self.weights.final_norm.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                @intCast(n_log),
                H_u32,
                constants.RMS_NORM_EPS,
            );
            self.ctx.barrier();

            self.dispatchLmHead(self.scratch.norm_buf.gpu_addr, self.scratch.logits_local.gpu_addr, @intCast(n_log));

            if ((flags & CtrlFlags.SAMPLE_TOPK) != 0) {
                self.ctx.barrier();
                self.kernels.dispatchTopKReduceLocal(
                    &self.ctx,
                    self.scratch.logits_local.gpu_addr,
                    self.scratch.topk_local.gpu_addr,
                    .{
                        .M = @intCast(n_log),
                        .V_local = LOCAL_VOCAB,
                        .vocab_offset = self.config.rank * LOCAL_VOCAB,
                        .k_out = 64,
                    },
                );
            }
        }

        self.ctx.encEnd();
        if (prof_on) {
            const now = nowNs();
            prof.enc_ns += now - t_seg;
            t_seg = now;
        }
        try self.ctx.submitAndWaitFast();
        if (prof_on) {
            prof.tail_gpu_ns += nowNs() - t_seg;
        }

        if (!batched_decode) {
            self.kv_len = pos_offset + B;
            if (!self.kv.paged and pos_offset + B > self.kv.swa_capacity) {
                self.swa_valid_start = @max(self.swa_valid_start, pos_offset + B - self.kv.swa_capacity);
            }
        }
    }

    pub inline fn pageTableRow(self: *Engine, slot_id: u32) []u32 {
        const stride = self.scratch.max_pages_per_seq;
        const base = @as(usize, slot_id) * stride;
        return self.scratch.page_table.asSlice(u32)[base .. base + stride];
    }

    pub fn clusterSyncPageTable(self: *Engine, slot_id: u32, start_page: usize, count: usize) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterSyncPageTable on rank 0");
        if (count == 0) return;
        const r = &(self.rdma orelse return);
        const row = self.pageTableRow(slot_id);
        if (count == 1) {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.sync_page_table),
                .seq_len = row[start_page], // single physical page_id
                .pos_offset = @intCast(start_page),
                .flags = 0xFFFF_FFFF, // inline 1-page fast path (0 payload msgs)
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
        } else {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.sync_page_table),
                .seq_len = @intCast(count),
                .pos_offset = @intCast(start_page),
                .flags = 0,
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            try r.broadcast(@ptrCast(row.ptr + start_page), count * 4, 0);
        }
    }

    pub fn clusterCopySwaSlot(self: *Engine, src_slot: u32, dst_slot: u32) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterCopySwaSlot on rank 0");
        if (src_slot == dst_slot) return;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.copy_swa_slot),
                .seq_len = src_slot,
                .pos_offset = dst_slot,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
        }
        self.kv.copySwaSlot(src_slot, dst_slot);
    }

    /// P7-L6: Compacts all 62 layers' KV entries (in 1 Metal CB) and optional `spec.tap_buf` rows
    /// from `pos_offset + src_nodes[i]` -> `pos_offset + i` for `i = 0..count-1` (monotonically increasing).
    pub fn compactKvTreeLocked(
        self: *Engine,
        slot_id: u32,
        pos_offset: usize,
        count: usize,
        src_nodes: *const [16]u8,
        compact_taps: bool,
    ) !void {
        if (count <= 1) return;
        const dummy_addr = self.scratch.dummy_zero.gpu_addr;
        const pt_addr = if (self.kv.paged) self.scratch.page_table.gpu_addr else dummy_addr;
        const max_pps: u32 = if (self.kv.paged) self.kv.max_pages_per_seq else 0;
        const kv_mode_u32 = kernels_mod.kvModeToU32(self.kv.mode);

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        for (0..self.weights.num_loaded_layers) |l| {
            const kvl = &self.kv.layers[l];
            const k_sc_addr = if (kvl.k_scales.isEmpty()) dummy_addr else kvl.k_scales.gpu_addr;
            const v_sc_addr = if (kvl.v_scales.isEmpty()) dummy_addr else kvl.v_scales.gpu_addr;
            self.kernels.dispatchCompactKvTreePath(
                &self.ctx,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                k_sc_addr,
                v_sc_addr,
                pt_addr,
                .{
                    .count = @intCast(count),
                    .HK = LOCAL_KV_HEADS,
                    .pos_offset = @intCast(pos_offset),
                    .kv_capacity = kvl.capacity,
                    .is_sliding = if (kvl.is_full) 0 else 1,
                    .kv_mode = kv_mode_u32,
                    .max_pages_per_seq = max_pps,
                    .slot_id = slot_id,
                    .src_nodes = src_nodes.*,
                },
            );
        }
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        if (compact_taps) {
            if (self.spec) |*sp| {
                if (!sp.tap_buf.isEmpty()) {
                    const row_bytes = spec_mod.NUM_TAP_LAYERS * constants.HIDDEN_SIZE * 2;
                    const tap_bytes = sp.tap_buf.asBytes();
                    for (0..count) |i| {
                        const src: usize = src_nodes[i];
                        if (src == i) continue;
                        tiger.assertAlways(src > i, "compactKvTreeLocked src_nodes must be monotonically increasing");
                        @memcpy(
                            tap_bytes[i * row_bytes .. (i + 1) * row_bytes],
                            tap_bytes[src * row_bytes .. (src + 1) * row_bytes],
                        );
                    }
                }
            }
        }
    }

    pub fn ensurePagedSlotCapacity(self: *Engine, slot_id: u32, end_pos: usize) !void {
        const pm = &(self.paged_mgr orelse return);
        const row = self.pageTableRow(slot_id);
        const dc_opt: ?*radix_draft_mod.RadixDraftCache = if (self.draft_cache) |*dc| dc else null;
        const old_len = try pm.ensurePagesWithDraftCache(slot_id, end_pos, row, dc_opt);
        const new_len = pm.slots[slot_id].pages.items.len;
        if (new_len > old_len) {
            try self.clusterSyncPageTable(slot_id, old_len, new_len - old_len);
        }
    }

    // ========================================================================
    // Rank 1 SPMD Worker Loop (0% Idle CPU via Blocking TCP Control Channel)
    // ========================================================================

    pub fn runWorkerLoop(self: *Engine) !void {
        tiger.assertAlways(self.config.rank == 1, "runWorkerLoop is for rank 1");
        const r = &(self.rdma orelse return error.MissingRdma);

        var peer_topk: [MAX_LOGITS_B]kernels_mod.LocalTopKOutput = undefined;

        while (true) {
            var hdr: CtrlHeader = undefined;
            r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader)) catch |err| {
                if (self.config.verbose) {
                    std.debug.print("[worker] rank=1 control channel closed ({s}), exiting cleanly.\n", .{@errorName(err)});
                }
                return;
            };

            const op: CtrlOp = std.enums.fromInt(CtrlOp, hdr.op) orelse return error.InvalidCtrlOp;
            switch (op) {
                .shutdown => {
                    if (self.config.verbose) std.debug.print("[worker] rank=1 received shutdown.\n", .{});
                    return;
                },
                .reset_kv => {
                    self.resetKvLocal();
                },
                .forward_tokens => {
                    const B: usize = hdr.seq_len;
                    const pos_offset: usize = hdr.pos_offset;
                    try r.broadcast(self.scratch.token_ids.host_ptr, B * 4, 0);
                    try self.forwardChunkForSlotLocked(B, pos_offset, hdr.slot_id, false, hdr.flags, hdr.logits_count, false);
                    try self.handlePostLogitsWorker(hdr.flags, hdr.logits_count, &peer_topk);
                },
                .forward_embeds => {
                    const B: usize = hdr.seq_len;
                    const pos_offset: usize = hdr.pos_offset;
                    try r.broadcast(self.scratch.branch_buf.host_ptr, B * constants.HIDDEN_SIZE * 2, 0);
                    try self.forwardChunkForSlotLocked(B, pos_offset, hdr.slot_id, true, hdr.flags, hdr.logits_count, false);
                    try self.handlePostLogitsWorker(hdr.flags, hdr.logits_count, &peer_topk);
                },
                .draft_ingest_ctx => {
                    if (self.spec) |*sp| {
                        try sp.ingestContextForSlot(
                            hdr.slot_id,
                            &self.ctx,
                            &self.kernels,
                            r,
                            hdr.logits_count, // row_start
                            hdr.seq_len, // n_tok
                            hdr.pos_offset, // ctx_pos
                        );
                    }
                },
                .draft_propose => {
                    if (self.spec) |*sp| {
                        const s = sp.effectiveSlot(hdr.slot_id);
                        sp.slot_ctx_len[s] = hdr.pos_offset;
                        if (s == 0) sp.ctx_len = hdr.pos_offset;
                        const temp: f32 = @bitCast(hdr.logits_count);
                        var dummy_rng = SplitMix64.init(1);
                        _ = try sp.proposeNeuralForSlotLocked(
                            hdr.slot_id,
                            &self.ctx,
                            &self.kernels,
                            r,
                            &self.weights,
                            hdr.seq_len, // anchor_tok
                            hdr.flags, // num_draft
                            temp,
                            &dummy_rng,
                        );
                    }
                },
                .sync_page_table => {
                    const row = self.pageTableRow(hdr.slot_id);
                    const start_page: usize = hdr.pos_offset;
                    if (hdr.flags == 0xFFFF_FFFF) {
                        row[start_page] = hdr.seq_len;
                    } else {
                        const cnt: usize = hdr.seq_len;
                        try r.broadcast(@ptrCast(row.ptr + start_page), cnt * 4, 0);
                    }
                },
                .copy_swa_slot => {
                    self.kv.copySwaSlot(hdr.seq_len, hdr.pos_offset);
                },
                .forward_batched_decode => {
                    const B: usize = hdr.seq_len;
                    var meta_buf: [MAX_DECODE_B * 3]u32 = undefined;
                    try r.broadcast(@ptrCast(&meta_buf), B * 3 * 4, 0);
                    @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], meta_buf[0..B]);
                    @memcpy(self.scratch.seq_slots.asSlice(u32)[0..B], meta_buf[B .. 2 * B]);
                    @memcpy(self.scratch.seq_pos.asSlice(u32)[0..B], meta_buf[2 * B .. 3 * B]);
                    try self.forwardChunkForSlotLocked(B, 0, 0, false, hdr.flags, hdr.logits_count, true);
                    try self.handlePostLogitsWorker(hdr.flags, hdr.logits_count, &peer_topk);
                },
                .forward_tree_verify => {
                    const B: usize = hdr.seq_len;
                    var payload: TreeWirePayload = undefined;
                    try r.broadcast(@ptrCast(&payload), @sizeOf(TreeWirePayload), 0);
                    @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], payload.tokens[0..B]);
                    const tctx = TreeVerifyContext{
                        .tree_masks = payload.tree_masks,
                        .pos_deltas = payload.pos_deltas,
                    };
                    try self.forwardChunkForSlotExLocked(B, hdr.pos_offset, hdr.slot_id, false, hdr.flags, hdr.logits_count, false, &tctx);
                    try self.handlePostLogitsWorker(hdr.flags, hdr.logits_count, &peer_topk);
                },
                .compact_kv_tree => {
                    var src_nodes: [16]u8 = undefined;
                    try r.broadcast(@ptrCast(&src_nodes), 16, 0);
                    try self.compactKvTreeLocked(hdr.slot_id, hdr.pos_offset, hdr.seq_len, &src_nodes, hdr.flags != 0);
                },
                .draft_copy_pages => {
                    const cnt: usize = hdr.seq_len;
                    var copy_buf: [96]u32 = undefined;
                    tiger.assertAlways(cnt <= 48, "draft_copy_pages cnt <= 48");
                    if (cnt > 0) {
                        try r.broadcast(@ptrCast(&copy_buf), cnt * 2 * 4, 0);
                        if (self.spec) |*sp| {
                            try sp.copyDraftPagesLocked(&self.ctx, hdr.slot_id, hdr.flags, copy_buf[0..cnt], copy_buf[cnt .. 2 * cnt]);
                        }
                    }
                },
                .draft_propose_tree => {
                    if (self.spec) |*sp| {
                        const s = sp.effectiveSlot(hdr.slot_id);
                        sp.slot_ctx_len[s] = hdr.pos_offset;
                        if (s == 0) sp.ctx_len = hdr.pos_offset;
                        const temp: f32 = @bitCast(hdr.logits_count);
                        const num_draft: usize = hdr.flags & 0xFF;
                        const enable_branches: bool = (hdr.flags & 0x100) != 0;
                        var dummy_rng = SplitMix64.init(1);
                        _ = try sp.proposeDFlash2TreeForSlotLocked(
                            hdr.slot_id,
                            &self.ctx,
                            &self.kernels,
                            r,
                            &self.weights,
                            hdr.seq_len,
                            num_draft,
                            temp,
                            enable_branches,
                            &dummy_rng,
                        );
                    }
                },
                .draft_propose_batched => {
                    const n_slots: usize = hdr.seq_len;
                    const num_draft: usize = hdr.flags;
                    var wire: [12]u32 = undefined; // [slot_ids(4), anchors(4), ctx_lens(4)]
                    try r.broadcast(@ptrCast(&wire), n_slots * 3 * 4, 0);
                    if (self.spec) |*sp| {
                        for (0..n_slots) |bi| {
                            const sid = wire[bi];
                            const s = sp.effectiveSlot(sid);
                            sp.slot_ctx_len[s] = wire[2 * n_slots + bi];
                            if (s == 0) sp.ctx_len = wire[2 * n_slots + bi];
                        }
                        var dummy_temps: [MAX_BATCH_SLOTS]f32 = @splat(0.0);
                        var dummy_rngs: [MAX_BATCH_SLOTS]SplitMix64 = .{
                            SplitMix64.init(1), SplitMix64.init(2), SplitMix64.init(3), SplitMix64.init(4),
                        };
                        var dummy_rng_ptrs: [MAX_BATCH_SLOTS]*SplitMix64 = .{
                            &dummy_rngs[0], &dummy_rngs[1], &dummy_rngs[2], &dummy_rngs[3],
                        };
                        var dummy_props: [MAX_BATCH_SLOTS]spec_mod.DraftProposal = undefined;
                        try sp.proposeDFlash2BatchedLocked(
                            wire[0..n_slots],
                            wire[n_slots .. 2 * n_slots],
                            num_draft,
                            dummy_temps[0..n_slots],
                            dummy_rng_ptrs[0..n_slots],
                            &self.ctx,
                            &self.kernels,
                            r,
                            &self.weights,
                            dummy_props[0..n_slots],
                        );
                    }
                },
                .draft_ingest_batched => {
                    const n_tok: usize = hdr.seq_len;
                    var wire: [spec_mod.MAX_DRAFT_BATCH * 3]u32 = undefined; // [src_rows, row_slots, row_pos]
                    try r.broadcast(@ptrCast(&wire), n_tok * 3 * 4, 0);
                    if (self.spec) |*sp| {
                        try sp.ingestContextBatched(
                            &self.ctx,
                            &self.kernels,
                            r,
                            wire[0..n_tok],
                            wire[n_tok .. 2 * n_tok],
                            wire[2 * n_tok .. 3 * n_tok],
                        );
                    }
                },
                .warm_gpu => {
                    // Move 37 R2 Rank-1 Zero-Gap GPU Keepalive + Layer-0 SLC Pre-Warm:
                    // Pulls Layer 0 qkvg_proj + o_proj weights hot into M5 Ultra SLC & locks AGX peak P-state!
                    const n_sweeps: usize = @min(@max(@as(usize, hdr.seq_len), 1), 8);
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    const lw0 = &self.weights.layers[0];
                    for (0..n_sweeps) |_| {
                        self.dispatchLinear(&lw0.qkvg_proj, self.scratch.norm_buf.gpu_addr, self.scratch.qkvg_buf.gpu_addr, 1);
                        self.dispatchLinear(&lw0.o_proj, self.scratch.attn_out.gpu_addr, self.scratch.branch_buf.gpu_addr, 1);
                    }
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                },
            }
        }
    }

    fn handlePostLogitsWorker(
        self: *Engine,
        flags: u32,
        logits_count: u32,
        peer_topk: *[MAX_LOGITS_B]kernels_mod.LocalTopKOutput,
    ) !void {
        const r = &(self.rdma orelse return);
        const n_log: usize = @min(@max(@as(usize, logits_count), 1), MAX_LOGITS_B);
        if ((flags & CtrlFlags.SAMPLE_TOPK) != 0) {
            try r.exchange(
                self.scratch.topk_local.host_ptr,
                @ptrCast(peer_topk),
                n_log * @sizeOf(kernels_mod.LocalTopKOutput),
            );
        }
        if ((flags & CtrlFlags.GATHER_FULL_LOGITS) != 0) {
            try r.broadcast(
                self.scratch.logits_local.host_ptr,
                n_log * LOCAL_VOCAB * 4,
                1,
            );
        }
    }

    // ========================================================================
    // Rank 0 Cluster Step Helpers
    // ========================================================================

    /// Move 37 R2: Fire non-blocking Rank-1 GPU keepalive + Layer-0 SLC pre-warm over TCP control channel
    /// whenever Rank 1 wakes from idle or waits during Rank-0 multimodal vision/audio encoding.
    pub fn clusterWarmRank1Gpu(self: *Engine, n_sweeps: u32) void {
        if (self.config.rank == 0) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.warm_gpu),
                    .seq_len = n_sweeps,
                };
                r.ctrlBroadcast(@ptrCast(&hdr), @sizeOf(CtrlHeader)) catch {};
            }
        }
    }

    /// Runs a chunk of token IDs across the cluster on slot 0.
    pub fn clusterForwardTokens(
        self: *Engine,
        tokens: []const u32,
        pos_offset: usize,
        flags: u32,
        logits_count: usize,
        out_peer_topk: ?[]kernels_mod.LocalTopKOutput,
    ) !void {
        return self.clusterForwardTokensForSlot(tokens, pos_offset, 0, flags, logits_count, out_peer_topk);
    }

    /// Runs a chunk of token IDs across the cluster on `slot_id` (0..MAX_BATCH_SLOTS-1).
    pub fn clusterForwardTokensForSlot(
        self: *Engine,
        tokens: []const u32,
        pos_offset: usize,
        slot_id: u32,
        flags: u32,
        logits_count: usize,
        out_peer_topk: ?[]kernels_mod.LocalTopKOutput,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterForwardTokens on rank 0");
        const B = tokens.len;
        if (self.paged_mgr) |*pm| {
            try self.ensurePagedSlotCapacity(slot_id, pos_offset + B);
            pm.recordSlotWriteEnd(slot_id, pos_offset + B);
        }
        @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], tokens);

        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.forward_tokens),
                .seq_len = @intCast(B),
                .pos_offset = @intCast(pos_offset),
                .flags = flags,
                .logits_count = @intCast(logits_count),
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            try r.broadcast(self.scratch.token_ids.host_ptr, B * 4, 0);
        }

        try self.forwardChunkForSlotLocked(B, pos_offset, slot_id, false, flags, logits_count, false);

        if (self.rdma) |*r| {
            if ((flags & CtrlFlags.SAMPLE_TOPK) != 0) {
                const dst = out_peer_topk orelse return error.MissingPeerTopKBuffer;
                try r.exchange(
                    self.scratch.topk_local.host_ptr,
                    @ptrCast(dst.ptr),
                    logits_count * @sizeOf(kernels_mod.LocalTopKOutput),
                );
            }
        }
    }

    /// Runs a chunk of pre-spliced BF16 embeddings (`[B, 8192]` already in `scratch.branch_buf`) on slot 0.
    pub fn clusterForwardEmbeds(
        self: *Engine,
        B: usize,
        pos_offset: usize,
        flags: u32,
        logits_count: usize,
        out_peer_topk: ?[]kernels_mod.LocalTopKOutput,
    ) !void {
        return self.clusterForwardEmbedsForSlot(B, pos_offset, 0, flags, logits_count, out_peer_topk);
    }

    /// Runs a chunk of pre-spliced BF16 embeddings (`[B, 8192]` already in `scratch.branch_buf`) on `slot_id`.
    pub fn clusterForwardEmbedsForSlot(
        self: *Engine,
        B: usize,
        pos_offset: usize,
        slot_id: u32,
        flags: u32,
        logits_count: usize,
        out_peer_topk: ?[]kernels_mod.LocalTopKOutput,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterForwardEmbeds on rank 0");
        if (self.paged_mgr) |*pm| {
            try self.ensurePagedSlotCapacity(slot_id, pos_offset + B);
            pm.recordSlotWriteEnd(slot_id, pos_offset + B);
        }
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.forward_embeds),
                .seq_len = @intCast(B),
                .pos_offset = @intCast(pos_offset),
                .flags = flags,
                .logits_count = @intCast(logits_count),
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            try r.broadcast(self.scratch.branch_buf.host_ptr, B * constants.HIDDEN_SIZE * 2, 0);
        }

        try self.forwardChunkForSlotLocked(B, pos_offset, slot_id, true, flags, logits_count, false);

        if (self.rdma) |*r| {
            if ((flags & CtrlFlags.SAMPLE_TOPK) != 0) {
                const dst = out_peer_topk orelse return error.MissingPeerTopKBuffer;
                try r.exchange(
                    self.scratch.topk_local.host_ptr,
                    @ptrCast(dst.ptr),
                    logits_count * @sizeOf(kernels_mod.LocalTopKOutput),
                );
            }
        }
    }

    /// Runs a continuous-batching decode step across `B` (`1..MAX_DECODE_B`) tokens/slots
    /// simultaneously, returning `B` top-64 logit summaries into `scratch.topk_local[0..B]` & `out_peer_topk[0..B]`.
    pub fn clusterForwardBatchedDecode(
        self: *Engine,
        tokens: []const u32,
        slots: []const u32,
        positions: []const u32,
        out_peer_topk: []kernels_mod.LocalTopKOutput,
    ) !void {
        return self.clusterForwardBatchedDecodeEx(tokens, slots, positions, false, out_peer_topk);
    }

    pub fn clusterForwardBatchedDecodeEx(
        self: *Engine,
        tokens: []const u32,
        slots: []const u32,
        positions: []const u32,
        capture_taps: bool,
        out_peer_topk: []kernels_mod.LocalTopKOutput,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterForwardBatchedDecode on rank 0");
        const B = tokens.len;
        tiger.assertAlways(B >= 1 and B <= MAX_DECODE_B, "batched decode B in 1..MAX_DECODE_B");
        tiger.assertEq(usize, slots.len, B, "slots.len == B");
        tiger.assertEq(usize, positions.len, B, "positions.len == B");

        for (0..B) |i| {
            try self.ensurePagedSlotCapacity(slots[i], @as(usize, positions[i]) + 1);
            if (self.paged_mgr) |*pm| {
                pm.recordSlotWriteEnd(slots[i], @as(usize, positions[i]) + 1);
            }
        }

        @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], tokens);
        @memcpy(self.scratch.seq_slots.asSlice(u32)[0..B], slots);
        @memcpy(self.scratch.seq_pos.asSlice(u32)[0..B], positions);

        const flags: u32 = CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK |
            (if (capture_taps) CtrlFlags.CAPTURE_TAPS else 0);
        if (self.rdma) |*r| {
            var meta_buf: [MAX_DECODE_B * 3]u32 = undefined;
            @memcpy(meta_buf[0..B], tokens);
            @memcpy(meta_buf[B .. 2 * B], slots);
            @memcpy(meta_buf[2 * B .. 3 * B], positions);
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.forward_batched_decode),
                .seq_len = @intCast(B),
                .flags = flags,
                .logits_count = @intCast(B),
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            try r.broadcast(@ptrCast(&meta_buf), B * 3 * 4, 0);
        }

        try self.forwardChunkForSlotLocked(B, 0, 0, false, flags, B, true);

        if (self.rdma) |*r| {
            try r.exchange(
                self.scratch.topk_local.host_ptr,
                @ptrCast(out_peer_topk.ptr),
                B * @sizeOf(kernels_mod.LocalTopKOutput),
            );
        }
    }

    /// P7-L6: Runs a 1..12 node speculative tree verification forward pass across both ranks.
    pub fn clusterForwardTreeVerifyForSlot(
        self: *Engine,
        tokens: []const u32,
        pos_offset: usize,
        slot_id: u32,
        tctx: *const TreeVerifyContext,
        flags: u32,
        out_peer_topk: []kernels_mod.LocalTopKOutput,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterForwardTreeVerifyForSlot on rank 0");
        const B = tokens.len;
        tiger.assertAlways(B >= 1 and B <= spec_tree.MAX_TREE_NODES, "tree verify B in 1..12");
        if (self.paged_mgr) |*pm| {
            try self.ensurePagedSlotCapacity(slot_id, pos_offset + B);
            pm.recordSlotWriteEnd(slot_id, pos_offset + B);
        }
        @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], tokens);

        if (self.rdma) |*r| {
            var payload = TreeWirePayload{
                .tree_masks = tctx.tree_masks,
                .pos_deltas = tctx.pos_deltas,
            };
            @memcpy(payload.tokens[0..B], tokens);
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.forward_tree_verify),
                .seq_len = @intCast(B),
                .pos_offset = @intCast(pos_offset),
                .flags = flags,
                .logits_count = @intCast(B),
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            try r.broadcast(@ptrCast(&payload), @sizeOf(TreeWirePayload), 0);
        }

        try self.forwardChunkForSlotExLocked(B, pos_offset, slot_id, false, flags, B, false, tctx);

        if (self.rdma) |*r| {
            if ((flags & CtrlFlags.SAMPLE_TOPK) != 0) {
                try r.exchange(
                    self.scratch.topk_local.host_ptr,
                    @ptrCast(out_peer_topk.ptr),
                    B * @sizeOf(kernels_mod.LocalTopKOutput),
                );
            }
        }
    }

    /// P7-L6: Compacts accepted off-spine tree path in KV cache + tap_buf across both ranks.
    pub fn clusterCompactKvTree(
        self: *Engine,
        slot_id: u32,
        pos_offset: usize,
        count: usize,
        src_nodes: *const [16]u8,
        compact_taps: bool,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterCompactKvTree on rank 0");
        if (count <= 1) return;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @backingInt(CtrlOp.compact_kv_tree),
                .seq_len = @intCast(count),
                .pos_offset = @intCast(pos_offset),
                .flags = if (compact_taps) 1 else 0,
                .slot_id = slot_id,
            };
            try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            var wire_nodes = src_nodes.*;
            try r.broadcast(@ptrCast(&wire_nodes), 16, 0);
        }
        try self.compactKvTreeLocked(slot_id, pos_offset, count, src_nodes, compact_taps);
    }

    /// P7-L7: Copies 64-tok DFlash2 KV pages between `slot_id`'s SWA ring and RadixDraftCache pool
    /// in SPMD lockstep across both ranks (`direction=0`: save ring->pool, `direction=1`: restore pool->ring).
    pub fn clusterDraftCopyPages(
        self: *Engine,
        slot_id: u32,
        direction: u32,
        ring_positions: []const u32,
        draft_page_ids: []const u32,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftCopyPages on rank 0");
        const sp = &(self.spec orelse return);
        const cnt = ring_positions.len;
        if (cnt == 0 or sp.mode != .dflash2 or sp.num_draft_pool_pages == 0) return;
        tiger.assertAlways(cnt <= 48, "clusterDraftCopyPages cnt <= 48");
        tiger.assertEq(usize, cnt, draft_page_ids.len, "clusterDraftCopyPages len mismatch");

        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var copy_buf: [96]u32 = undefined;
                @memcpy(copy_buf[0..cnt], ring_positions);
                @memcpy(copy_buf[cnt .. 2 * cnt], draft_page_ids);
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_copy_pages),
                    .seq_len = @intCast(cnt),
                    .flags = direction,
                    .slot_id = slot_id,
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
                try r.broadcast(@ptrCast(&copy_buf), cnt * 2 * 4, 0);
            }
        }
        try sp.copyDraftPagesLocked(&self.ctx, slot_id, direction, ring_positions, draft_page_ids);
    }

    /// Phase 8 Lever P8-L1: Batched multi-slot DFlash2 draft proposal across both ranks (1 pass for 2..4 slots!).
    pub fn clusterDraftProposeBatched(
        self: *Engine,
        slot_ids: []const u32,
        anchors: []const u32,
        num_draft: usize,
        temps: []const f32,
        rng_ptrs: []const *SplitMix64,
        out_props: []spec_mod.DraftProposal,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftProposeBatched on rank 0");
        const sp = &(self.spec orelse return);
        const n = slot_ids.len;
        if (n == 0) return;
        tiger.assertAlways(n <= MAX_BATCH_SLOTS, "clusterDraftProposeBatched n <= MAX_BATCH_SLOTS");
        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var wire: [12]u32 = undefined;
                for (0..n) |i| {
                    wire[i] = slot_ids[i];
                    wire[n + i] = anchors[i];
                    const s = sp.effectiveSlot(slot_ids[i]);
                    wire[2 * n + i] = @intCast(if (s == 0 and sp.ctx_len > 0) sp.ctx_len else sp.slot_ctx_len[s]);
                }
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_propose_batched),
                    .seq_len = @intCast(n),
                    .flags = @intCast(num_draft),
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
                try r.broadcast(@ptrCast(&wire), n * 3 * 4, 0);
            }
        }
        const rdma_ptr: ?*rdma_mod.Rdma = if (sp.world_size > 1) (if (self.rdma) |*r| r else null) else null;
        try sp.proposeDFlash2BatchedLocked(slot_ids, anchors, num_draft, temps, rng_ptrs, &self.ctx, &self.kernels, rdma_ptr, &self.weights, out_props);
    }

    /// Phase 8 Lever P8-L1: Batched multi-slot DFlash2 context ingest across both ranks (1 pass for all accepted rows!).
    pub fn clusterDraftIngestBatched(
        self: *Engine,
        src_tap_rows: []const u32,
        row_slots: []const u32,
        row_pos: []const u32,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftIngestBatched on rank 0");
        const sp = &(self.spec orelse return);
        const n = src_tap_rows.len;
        if (n == 0) return;
        tiger.assertAlways(n <= spec_mod.MAX_DRAFT_BATCH, "clusterDraftIngestBatched n <= MAX_DRAFT_BATCH");
        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var wire: [spec_mod.MAX_DRAFT_BATCH * 3]u32 = undefined;
                @memcpy(wire[0..n], src_tap_rows);
                @memcpy(wire[n .. 2 * n], row_slots);
                @memcpy(wire[2 * n .. 3 * n], row_pos);
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_ingest_batched),
                    .seq_len = @intCast(n),
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
                try r.broadcast(@ptrCast(&wire), n * 3 * 4, 0);
            }
        }
        const rdma_ptr: ?*rdma_mod.Rdma = if (sp.world_size > 1) (if (self.rdma) |*r| r else null) else null;
        try sp.ingestContextBatched(&self.ctx, &self.kernels, rdma_ptr, src_tap_rows, row_slots, row_pos);
    }

    /// P7-L7: Restores pinned `PrepareSlotResult` draft pages into `slot_id`'s SWA ring and ALWAYS unpins them.
    pub fn restoreDraftPagesFromPrep(self: *Engine, slot_id: u32, prep: *const PrepareSlotResult) !void {
        if (prep.draft_restore_count == 0) return;
        const dc = &(self.draft_cache orelse return);
        const n = prep.draft_restore_count;
        defer dc.unpinPages(prep.draft_restore_pages[0..n]);

        var ring_pos: [MAX_DRAFT_RESTORE_PAGES]u32 = undefined;
        for (0..n) |i| {
            ring_pos[i] = @intCast(prep.draft_restore_start_tok + i * radix_mod.PAGE_TOKENS);
        }
        try self.clusterDraftCopyPages(slot_id, 1, ring_pos[0..n], prep.draft_restore_pages[0..n]);
        if (self.spec) |*sp| {
            sp.setSlotRange(slot_id, prep.draft_restore_start_tok, prep.draft_restore_end_tok);
        }
    }

    /// P7-L7: Saves any uncached intact 64-tok DFlash2 KV blocks of `slot_id` into the RadixDraftCache GPU pool.
    /// Must be called AFTER `pm.commitBlocks` (so target page IDs are canonical) and BEFORE `pm.releaseSlotPins`.
    pub fn saveDraftPagesForSlot(self: *Engine, slot_id: u32, verified_len: usize) !void {
        const dc = &(self.draft_cache orelse return);
        const pm = &(self.paged_mgr orelse return);
        const sp = &(self.spec orelse return);
        if (sp.mode != .dflash2 or sp.num_draft_pool_pages == 0) return;

        const s = sp.effectiveSlot(slot_id);
        if (!sp.slot_has_ctx[s]) return;
        const clen = sp.slot_ctx_len[s];
        const vstart = sp.slot_valid_start[s];
        const min_intact = @max(vstart, if (clen > spec_mod.DRAFT_KV_CAPACITY) (clen - spec_mod.DRAFT_KV_CAPACITY) else 0);
        const slot_pages = pm.slots[slot_id].pages.items;
        const full_blocks = @min(@min(verified_len, clen) / radix_mod.PAGE_TOKENS, slot_pages.len);
        if (full_blocks == 0) return;

        var ring_pos: [48]u32 = undefined;
        var draft_pids: [48]u32 = undefined;
        var pinned_pids: [48]u32 = undefined;
        var copy_n: usize = 0;
        var pin_n: usize = 0;
        defer if (pin_n > 0) dc.unpinPages(pinned_pids[0..pin_n]);

        const start_block = (min_intact + radix_mod.PAGE_TOKENS - 1) / radix_mod.PAGE_TOKENS;
        var b = start_block;
        while (b < full_blocks and pin_n < 48) : (b += 1) {
            const tok_start = b * radix_mod.PAGE_TOKENS;
            if (tok_start + radix_mod.PAGE_TOKENS > clen) break;
            const target_pid = slot_pages[b];
            const op = dc.storeMappingAndPin(target_pid) catch break;
            pinned_pids[pin_n] = op.draft_page_id;
            pin_n += 1;
            if (!op.already_present) {
                ring_pos[copy_n] = @intCast(tok_start);
                draft_pids[copy_n] = op.draft_page_id;
                copy_n += 1;
            }
        }
        if (copy_n > 0) {
            try self.clusterDraftCopyPages(slot_id, 0, ring_pos[0..copy_n], draft_pids[0..copy_n]);
        }
    }

    pub fn hasActiveNeuralSpec(self: *const Engine) bool {
        if (self.spec_bypass) return false;
        if (self.spec) |*sp| return sp.mode != .pld;
        return false;
    }

    pub fn hasActiveSpec(self: *const Engine) bool {
        if (self.spec_bypass) return false;
        return self.spec != null;
    }

    pub fn useTreeSpec(self: *const Engine, temperature: f32) bool {
        return switch (self.config.spec_tree_mode) {
            .off => false,
            .on => true,
            .auto => temperature > 0.0,
        };
    }

    /// Broadcasts `draft_ingest_ctx` and runs `sp.ingestContext` in SPMD lockstep across both ranks.
    pub fn clusterDraftIngest(self: *Engine, row_start: usize, n_tok: usize, pos_offset: usize) !void {
        return self.clusterDraftIngestForSlot(0, row_start, n_tok, pos_offset);
    }

    pub fn clusterDraftIngestForSlot(self: *Engine, slot_id: u32, row_start: usize, n_tok: usize, pos_offset: usize) !void {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftIngest on rank 0");
        const sp = &(self.spec orelse return);
        if (sp.mode == .pld or n_tok == 0) {
            sp.recordSlotIngestRange(slot_id, pos_offset, n_tok);
            return;
        }
        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_ingest_ctx),
                    .seq_len = @intCast(n_tok),
                    .pos_offset = @intCast(pos_offset),
                    .logits_count = @intCast(row_start),
                    .slot_id = slot_id,
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            }
        }
        const rdma_ptr: ?*rdma_mod.Rdma = if (sp.world_size > 1) (if (self.rdma) |*r| r else null) else null;
        try sp.ingestContextForSlot(
            slot_id,
            &self.ctx,
            &self.kernels,
            rdma_ptr,
            row_start,
            n_tok,
            pos_offset,
        );
    }

    /// Broadcasts `draft_propose` and runs `sp.proposeNeuralLocked` in SPMD lockstep across both ranks.
    pub fn clusterDraftPropose(
        self: *Engine,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: *SplitMix64,
    ) !spec_mod.DraftProposal {
        return self.clusterDraftProposeForSlot(0, anchor_tok, num_draft, temperature, rng);
    }

    pub fn clusterDraftProposeForSlot(
        self: *Engine,
        slot_id: u32,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: *SplitMix64,
    ) !spec_mod.DraftProposal {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftPropose on rank 0");
        const sp = &(self.spec orelse return .{});
        if (sp.mode == .pld or num_draft == 0) return .{};
        const s = sp.effectiveSlot(slot_id);
        const cur_ctx = if (s == 0 and sp.ctx_len > 0) sp.ctx_len else sp.slot_ctx_len[s];
        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_propose),
                    .seq_len = anchor_tok,
                    .pos_offset = @intCast(cur_ctx),
                    .flags = @intCast(num_draft),
                    .logits_count = @bitCast(temperature),
                    .slot_id = slot_id,
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            }
        }
        const rdma_ptr: ?*rdma_mod.Rdma = if (sp.world_size > 1) (if (self.rdma) |*r| r else null) else null;
        return sp.proposeNeuralForSlotLocked(
            slot_id,
            &self.ctx,
            &self.kernels,
            rdma_ptr,
            &self.weights,
            anchor_tok,
            num_draft,
            temperature,
            rng,
        );
    }

    /// P7-L6: Broadcasts `draft_propose_tree` and builds a lossless 12-node 2-branch DFlash2 tree.
    pub fn clusterDraftProposeTreeForSlot(
        self: *Engine,
        slot_id: u32,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        enable_branches: bool,
        rng: *SplitMix64,
    ) !spec_tree.DraftTree {
        tiger.assertAlways(self.config.rank == 0, "clusterDraftProposeTreeForSlot on rank 0");
        const sp = &(self.spec orelse return spec_tree.DraftTree.initRoot(anchor_tok));
        if (sp.mode != .dflash2 or num_draft == 0) return spec_tree.DraftTree.initRoot(anchor_tok);
        const s = sp.effectiveSlot(slot_id);
        const cur_ctx = if (s == 0 and sp.ctx_len > 0) sp.ctx_len else sp.slot_ctx_len[s];
        if (sp.world_size > 1) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{
                    .op = @backingInt(CtrlOp.draft_propose_tree),
                    .seq_len = anchor_tok,
                    .pos_offset = @intCast(cur_ctx),
                    .flags = @as(u32, @intCast(num_draft & 0xFF)) | (if (enable_branches) @as(u32, 0x100) else 0),
                    .logits_count = @bitCast(temperature),
                    .slot_id = slot_id,
                };
                try r.ctrlBroadcast(&hdr, @sizeOf(CtrlHeader));
            }
        }
        const rdma_ptr: ?*rdma_mod.Rdma = if (sp.world_size > 1) (if (self.rdma) |*r| r else null) else null;
        return sp.proposeDFlash2TreeForSlotLocked(
            slot_id,
            &self.ctx,
            &self.kernels,
            rdma_ptr,
            &self.weights,
            anchor_tok,
            num_draft,
            temperature,
            enable_branches,
            rng,
        );
    }

    /// Shared speculative-aware decode loop for both text (`generateTokens`) and multimodal (`generateRequest`).
    fn runDecodeLoop(
        self: *Engine,
        slot_id: u32,
        first_tok: u32,
        max_tokens: u32,
        sampling: SamplingParams,
        stop_on_eos: bool,
        track_cached_tokens: bool,
        rng: *SplitMix64,
        on_token_ctx: ?*anyopaque,
        on_token: ?srv.TokenCallback,
    ) !struct { gen_count: u32, finish_reason: srv.FinishReason } {
        const local_topks = self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        var peer_topks: [MAX_LOGITS_B]kernels_mod.LocalTopKOutput = undefined;

        var next_tok = first_tok;
        var gen_count: u32 = 0;
        var finish_reason: srv.FinishReason = .length;

        const spec_active = self.hasActiveSpec();
        const neural_active = self.hasActiveNeuralSpec();

        while (gen_count < max_tokens) {
            gen_count += 1;
            if (track_cached_tokens) try self.cached_tokens.append(self.allocator, next_tok);

            if (on_token) |cb| {
                if (!cb(on_token_ctx, next_tok)) {
                    finish_reason = if (ct.isStopToken(next_tok)) .stop else .aborted;
                    break;
                }
            }
            if (stop_on_eos and ct.isStopToken(next_tok)) {
                finish_reason = .stop;
                break;
            }
            if (gen_count >= max_tokens or self.kv_len >= self.kv.max_ctx) {
                finish_reason = .length;
                break;
            }

            if (!spec_active) {
                const tok_arr = [1]u32{next_tok};
                try self.clusterForwardTokensForSlot(
                    &tok_arr,
                    self.kv_len,
                    slot_id,
                    CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK,
                    1,
                    peer_topks[0..1],
                );
                next_tok = mergeAndSampleToken(
                    &local_topks[0],
                    if (self.config.world_size == 2) &peer_topks[0] else &local_topks[0],
                    sampling,
                    rng,
                );
                continue;
            }

            // Lossless Speculative Decoding Cycle (PLD / DFlash2 / DSpark / P7-L6 Tree)
            const sp = &self.spec.?;
            const rem_gen: usize = @intCast(max_tokens - gen_count);
            const rem_ctx: usize = self.kv.max_ctx - self.kv_len;
            const max_k = @min(self.config.draft_k, spec_mod.MAX_DRAFT_TOKENS);
            const k_want: usize = if (rem_gen > 1 and rem_ctx > 1 and max_k > 0)
                @min(max_k, @min(rem_gen - 1, rem_ctx - 1))
            else
                0;

            var prop = spec_mod.DraftProposal{};
            var tree_opt_val: ?spec_tree.DraftTree = null;
            const t_d0 = nowNs();
            if (k_want > 0) {
                // 1. O(1) PLD fast-path (standalone uses 3/4-gram; hybrid uses strict 6/8-gram tile-0 capped <= 7!)
                if (sp.mode == .pld or sp.enable_pld) {
                    const pld_k = if (sp.mode == .pld)
                        sp.pld.propose(next_tok, prop.tokens[0..k_want], 3)
                    else
                        sp.pld.proposeStrict68(next_tok, prop.tokens[0..@min(k_want, 7)]);
                    if (pld_k > 0) {
                        prop.count = pld_k;
                        prop.from_pld = true;
                        sp.stats.pld_cycles += 1;
                    }
                }
                // 2. Neural draft proposal (P7-L6 / P10-L7a Tree DFlash2, linear DFlash2, or DSpark)
                if (prop.count == 0 and neural_active) {
                    const tree_cap: usize = if (self.config.spec_tree_16) spec_tree.MAX_TREE_NODES else spec_tree.DEFAULT_TREE_NODES;
                    if (self.useTreeSpec(sampling.temperature) and sp.mode == .dflash2 and k_want >= 2 and rem_ctx >= tree_cap) {
                        tree_opt_val = try self.clusterDraftProposeTreeForSlot(slot_id, next_tok, k_want, sampling.temperature, true, rng);
                    } else {
                        prop = try self.clusterDraftProposeForSlot(slot_id, next_tok, k_want, sampling.temperature, rng);
                    }
                }
            }
            const t_d1 = nowNs();
            sp.stats.draft_ns += t_d1 - t_d0;

            const step_pos = self.kv_len;
            const tap_flag: u32 = if (neural_active) CtrlFlags.CAPTURE_TAPS else 0;

            if (tree_opt_val) |*tree| {
                const B = tree.count;
                var tctx = TreeVerifyContext{};
                for (0..B) |i| {
                    tctx.tree_masks[i] = tree.ancestor_masks[i];
                    tctx.pos_deltas[i] = @intCast(tree.pos_deltas[i]);
                }
                try self.clusterForwardTreeVerifyForSlot(
                    tree.tokens[0..B],
                    step_pos,
                    slot_id,
                    &tctx,
                    CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
                    peer_topks[0..B],
                );
                sp.stats.verify_ns += nowNs() - t_d1;

                const peer_slice = if (self.config.world_size == 2) peer_topks[0..B] else local_topks[0..B];
                const tvr = spec_tree.verifyTree(
                    tree,
                    local_topks[0..B],
                    peer_slice,
                    sampling.temperature,
                    sampling.top_p,
                    sampling.top_k,
                    rng,
                );

                sp.stats.cycles += 1;
                sp.stats.proposed_tokens += B - 1;
                sp.stats.accepted_tokens += tvr.accepted_count;

                var stopped = false;
                var emitted_acc: usize = 0;
                for (0..tvr.accepted_count) |k| {
                    const acc_tok = tvr.accepted_tokens[k];
                    gen_count += 1;
                    emitted_acc += 1;
                    if (track_cached_tokens) try self.cached_tokens.append(self.allocator, acc_tok);
                    if (on_token) |cb| {
                        if (!cb(on_token_ctx, acc_tok)) {
                            finish_reason = if (ct.isStopToken(acc_tok)) .stop else .aborted;
                            stopped = true;
                            break;
                        }
                    }
                    if (stop_on_eos and ct.isStopToken(acc_tok)) {
                        finish_reason = .stop;
                        stopped = true;
                        break;
                    }
                    if (gen_count >= max_tokens) {
                        finish_reason = .length;
                        stopped = true;
                        break;
                    }
                }
                sp.stats.emitted_tokens += if (stopped) emitted_acc else (tvr.accepted_count + 1);

                const path_len = 1 + emitted_acc;
                var src_nodes: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
                var need_compact = false;
                for (0..emitted_acc) |k| {
                    src_nodes[1 + k] = tvr.accepted_nodes[k];
                    if (tvr.accepted_nodes[k] != 1 + k) need_compact = true;
                }
                if (need_compact) {
                    try self.clusterCompactKvTree(slot_id, step_pos, path_len, &src_nodes, neural_active);
                }
                self.kv_len = step_pos + path_len;

                if (sp.mode == .pld or sp.enable_pld) {
                    var path_toks: [spec_mod.MAX_VERIFY_B]u32 = undefined;
                    path_toks[0] = next_tok;
                    for (0..emitted_acc) |k| path_toks[1 + k] = tvr.accepted_tokens[k];
                    try sp.pld.appendTokens(path_toks[0..path_len]);
                }

                if (neural_active) {
                    const t_i0 = nowNs();
                    try self.clusterDraftIngestForSlot(slot_id, 0, path_len, step_pos);
                    sp.stats.draft_ns += nowNs() - t_i0;
                }
                if (stopped) break;
                next_tok = tvr.bonus_token;
                continue;
            }

            if (prop.count == 0) {
                // Fallback single-token step (PLD miss or final 1 token remaining)
                const tok_arr = [1]u32{next_tok};
                try self.clusterForwardTokensForSlot(
                    &tok_arr,
                    step_pos,
                    slot_id,
                    CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
                    1,
                    peer_topks[0..1],
                );
                sp.stats.verify_ns += nowNs() - t_d1;
                sp.stats.cycles += 1;
                sp.stats.emitted_tokens += 1;
                if (sp.mode == .pld or sp.enable_pld) {
                    try sp.pld.appendTokens(&tok_arr);
                }
                if (neural_active) {
                    try self.clusterDraftIngestForSlot(slot_id, 0, 1, step_pos);
                }
                next_tok = mergeAndSampleToken(
                    &local_topks[0],
                    if (self.config.world_size == 2) &peer_topks[0] else &local_topks[0],
                    sampling,
                    rng,
                );
                continue;
            }

            // Target block verification: B = 1 + K ([next_tok, d_0 .. d_{K-1}])
            const B = 1 + prop.count;
            var verify_toks: [spec_mod.MAX_VERIFY_B]u32 = undefined;
            verify_toks[0] = next_tok;
            @memcpy(verify_toks[1..B], prop.tokens[0..prop.count]);

            try self.clusterForwardTokensForSlot(
                verify_toks[0..B],
                step_pos,
                slot_id,
                CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag,
                B,
                peer_topks[0..B],
            );
            const t_v1 = nowNs();
            sp.stats.verify_ns += t_v1 - t_d1;

            const peer_slice = if (self.config.world_size == 2) peer_topks[0..B] else local_topks[0..B];
            const vr = spec_mod.verifyBlock(
                &prop,
                local_topks[0..B],
                peer_slice,
                sampling.temperature,
                sampling.top_p,
                sampling.top_k,
                rng,
            );

            // Rewind kv_len to exact verified prefix [step_pos .. step_pos + 1 + vr.accepted)
            self.kv_len = step_pos + 1 + vr.accepted;

            sp.stats.cycles += 1;
            sp.stats.proposed_tokens += prop.count;
            sp.stats.accepted_tokens += vr.accepted;

            if (sp.mode == .pld or sp.enable_pld) {
                try sp.pld.appendTokens(verify_toks[0 .. 1 + vr.accepted]);
            }

            // Emit accepted draft tokens (respecting callbacks, EOS, and max_tokens)
            var stopped = false;
            var emitted_acc: usize = 0;
            for (0..vr.accepted) |k| {
                const acc_tok = prop.tokens[k];
                gen_count += 1;
                emitted_acc += 1;
                if (track_cached_tokens) try self.cached_tokens.append(self.allocator, acc_tok);
                if (on_token) |cb| {
                    if (!cb(on_token_ctx, acc_tok)) {
                        finish_reason = if (ct.isStopToken(acc_tok)) .stop else .aborted;
                        stopped = true;
                        break;
                    }
                }
                if (stop_on_eos and ct.isStopToken(acc_tok)) {
                    finish_reason = .stop;
                    stopped = true;
                    break;
                }
                if (gen_count >= max_tokens) {
                    finish_reason = .length;
                    stopped = true;
                    break;
                }
            }
            sp.stats.emitted_tokens += if (stopped) emitted_acc else (vr.accepted + 1);

            if (stopped) {
                // Keep kv_len and draft KV synced to exact emitted prefix for prefix-cache safety
                self.kv_len = step_pos + 1 + emitted_acc;
                if (neural_active) {
                    try self.clusterDraftIngestForSlot(slot_id, 0, 1 + emitted_acc, step_pos);
                }
                break;
            }

            if (neural_active) {
                const t_i0 = nowNs();
                try self.clusterDraftIngestForSlot(slot_id, 0, 1 + vr.accepted, step_pos);
                sp.stats.draft_ns += nowNs() - t_i0;
            }
            next_tok = vr.bonus_token;
        }

        return .{ .gen_count = gen_count, .finish_reason = finish_reason };
    }

    /// Phase 18 Lever P18-L1: Selects a prefill chunk size <= max_chunk that guarantees SWA ring safety
    /// (B <= swa_capacity - SLIDING_WINDOW for non-v4, or even B with B/2 <= swa_capacity - SLIDING_WINDOW
    /// for prefill_v4) AND unlocks prefill_v4 on large odd prompts (e.g. 2,923 -> 2,922 + 1)!
    pub fn pickPrefillStep(self: *const Engine, rem: usize) usize {
        var step = @min(rem, self.scratch.max_chunk);
        const max_non_v4 = self.kv.swa_capacity - constants.SLIDING_WINDOW;
        const can_v4 = self.config.prefill_v4 and self.rdma != null and self.tap_layer_mask == 0 and self.weights.layers[0].o_proj.format != .fp8;
        if (step > max_non_v4 and !(can_v4 and step >= 512 and (step + 1) / 2 <= max_non_v4)) {
            step = max_non_v4;
        }
        return step;
    }

    inline fn draftTapRowStart(self: *const Engine, step: usize, pos: usize, ov_start: usize) usize {
        const cap = if (self.spec) |*sp| sp.max_ctx_batch else step;
        const tap_base = if (step > cap) (step - cap) else 0;
        const rel = ov_start - pos;
        tiger.assertAlways(rel >= tap_base, "draftTapRowStart inside captured tail");
        return rel - tap_base;
    }

    /// Evaluates full 202,048-dim FP32 logits for every token in `tokens` (calling `on_logits(pos, logits_202048)`).
    /// Used by `logits` and `kld` verification subcommands!
    pub fn evalFullLogits(
        self: *Engine,
        tokens: []const u32,
        eval_positions: []const usize,
        on_logits_ctx: ?*anyopaque,
        on_logits: *const fn (ctx: ?*anyopaque, pos: usize, logits: []const f32) anyerror!void,
    ) !void {
        tiger.assertAlways(self.config.rank == 0, "evalFullLogits on rank 0");
        try self.resetKvCluster();
        defer if (self.paged_mgr) |*pm| pm.invalidateSlot(0);

        const full_logits = try self.allocator.alloc(f32, constants.VOCAB_SIZE);
        defer self.allocator.free(full_logits);
        const peer_buf = try self.allocator.alloc(f32, MAX_LOGITS_B * LOCAL_VOCAB);
        defer self.allocator.free(peer_buf);

        // Sort/walk eval_positions (assume ascending; prefill up to each window cleanly)
        var pos: usize = 0;
        var ev_idx: usize = 0;
        while (pos < tokens.len and ev_idx < eval_positions.len) {
            const next_ev = eval_positions[ev_idx];
            if (next_ev < pos) {
                ev_idx += 1;
                continue;
            }

            // Fast-forward non-evaluated prefix chunks safely respecting SWA capacity & prefill_v4
            while (pos < next_ev) {
                const step = self.pickPrefillStep(next_ev - pos);
                const chunk = tokens[pos .. pos + step];
                try self.clusterForwardTokens(chunk, pos, 0, 1, null);
                pos += step;
            }

            // Batch up to MAX_LOGITS_B consecutive evaluated positions together!
            var batch_len: usize = 1;
            while (ev_idx + batch_len < eval_positions.len and
                batch_len < MAX_LOGITS_B and
                eval_positions[ev_idx + batch_len] == pos + batch_len)
            {
                batch_len += 1;
            }

            const chunk = tokens[pos .. pos + batch_len];
            const flags = CtrlFlags.COMPUTE_LOGITS | CtrlFlags.GATHER_FULL_LOGITS;
            try self.clusterForwardTokens(chunk, pos, flags, batch_len, null);

            // Gather rank 1's vocab half [batch_len, 101024]
            if (self.rdma) |*r| {
                try r.broadcast(@ptrCast(peer_buf.ptr), batch_len * LOCAL_VOCAB * 4, 1);
            }

            const local_all = self.scratch.logits_local.asConstSlice(f32);
            for (0..batch_len) |b| {
                @memcpy(full_logits[0..LOCAL_VOCAB], local_all[b * LOCAL_VOCAB .. (b + 1) * LOCAL_VOCAB]);
                if (self.config.world_size == 2) {
                    @memcpy(full_logits[LOCAL_VOCAB .. 2 * LOCAL_VOCAB], peer_buf[b * LOCAL_VOCAB .. (b + 1) * LOCAL_VOCAB]);
                } else {
                    @memset(full_logits[LOCAL_VOCAB .. 2 * LOCAL_VOCAB], 0.0);
                }
                try on_logits(on_logits_ctx, pos + b, full_logits);
            }

            pos += batch_len;
            ev_idx += batch_len;
        }
    }

    // ========================================================================
    // Rank 0 Multimodal Encoding & Prompt Expansion
    // ========================================================================

    fn encodeMultimodalPrompt(
        self: *Engine,
        prompt: []const u8,
        attachments: []const ct.MediaAttachment,
    ) !EncodedAttachments {
        const mm = &(self.multimodal orelse return error.MultimodalNotLoaded);
        const tok = &(self.tokenizer orelse return error.TokenizerNotLoaded);

        var img_list: std.ArrayList(mm_mod.EncodedMedia) = .empty;
        errdefer {
            for (img_list.items) |m| m.deinit(&self.ctx);
            img_list.deinit(self.allocator);
        }
        var vid_list: std.ArrayList(mm_mod.EncodedVideo) = .empty;
        errdefer {
            for (vid_list.items) |v| v.deinit(&self.ctx, self.allocator);
            vid_list.deinit(self.allocator);
        }
        var aud_list: std.ArrayList(mm_mod.EncodedMedia) = .empty;
        errdefer {
            for (aud_list.items) |a| a.deinit(&self.ctx);
            aud_list.deinit(self.allocator);
        }

        var img_reps: std.ArrayList([]u8) = .empty;
        defer {
            for (img_reps.items) |s| self.allocator.free(s);
            img_reps.deinit(self.allocator);
        }
        var vid_reps: std.ArrayList([]u8) = .empty;
        defer {
            for (vid_reps.items) |s| self.allocator.free(s);
            vid_reps.deinit(self.allocator);
        }
        var aud_reps: std.ArrayList([]u8) = .empty;
        defer {
            for (aud_reps.items) |s| self.allocator.free(s);
            aud_reps.deinit(self.allocator);
        }

        for (attachments) |att| {
            const url_z = try std.fmt.allocPrintSentinel(self.allocator, "{s}", .{att.url}, 0);
            defer self.allocator.free(url_z);

            const fmt_str = att.format orelse "";
            const det_str = att.detail orelse "";
            switch (att.kind) {
                .image => {
                    const cache_key = media_cache_mod.MediaFeatureCache.computeKey(.image, att.url, fmt_str, det_str);
                    const enc = blk: {
                        if (self.media_cache) |*mc| {
                            if (mc.get(cache_key)) |hit| {
                                const buf = try self.ctx.allocBuf(hit.embeds_bf16.len * 2);
                                errdefer self.ctx.freeBuf(buf);
                                @memcpy(buf.slice(u16)[0..hit.embeds_bf16.len], hit.embeds_bf16);
                                break :blk mm_mod.EncodedMedia{ .gpu_buf = buf, .num_tokens = hit.num_tokens };
                            }
                        }
                        const fresh = try mm.encodeImage(self.allocator, url_z);
                        errdefer fresh.deinit(&self.ctx);
                        if (self.media_cache) |*mc| {
                            mc.put(cache_key, .{
                                .kind = .image,
                                .num_tokens = @intCast(fresh.num_tokens),
                                .embeds_bf16 = fresh.gpu_buf.slice(u16)[0 .. fresh.num_tokens * constants.HIDDEN_SIZE],
                            }) catch {};
                        }
                        break :blk fresh;
                    };
                    errdefer enc.deinit(&self.ctx);
                    try img_list.append(self.allocator, enc);

                    // Exact match to image_processing.py:image_tokens(n)
                    var rep: std.ArrayList(u8) = .empty;
                    errdefer rep.deinit(self.allocator);
                    try rep.appendSlice(self.allocator, "<|image_start|>");
                    for (0..enc.num_tokens) |_| {
                        try rep.appendSlice(self.allocator, "<|patch|>");
                    }
                    try rep.appendSlice(self.allocator, "<|image_end|>");
                    try img_reps.append(self.allocator, try rep.toOwnedSlice(self.allocator));
                },
                .video => {
                    const cache_key = media_cache_mod.MediaFeatureCache.computeKey(.video, att.url, fmt_str, det_str);
                    const enc = blk: {
                        if (self.media_cache) |*mc| {
                            if (mc.get(cache_key)) |hit| {
                                if (hit.timestamps.len > 0) {
                                    const buf = try self.ctx.allocBuf(hit.embeds_bf16.len * 2);
                                    errdefer self.ctx.freeBuf(buf);
                                    @memcpy(buf.slice(u16)[0..hit.embeds_bf16.len], hit.embeds_bf16);
                                    const ts = try self.allocator.dupe(f64, hit.timestamps);
                                    errdefer self.allocator.free(ts);
                                    break :blk mm_mod.EncodedVideo{
                                        .gpu_buf = buf,
                                        .num_tokens = hit.num_tokens,
                                        .timestamps = ts,
                                        .tokens_per_group = hit.tokens_per_group,
                                        .grid_thw = .{ ts.len, 0, 0 },
                                    };
                                }
                            }
                        }
                        const fresh = try mm.encodeVideo(self.allocator, url_z, 2.0);
                        errdefer fresh.deinit(&self.ctx, self.allocator);
                        if (self.media_cache) |*mc| {
                            mc.put(cache_key, .{
                                .kind = .video,
                                .num_tokens = @intCast(fresh.num_tokens),
                                .frame_count = @intCast(fresh.timestamps.len),
                                .timestamps = fresh.timestamps,
                                .tokens_per_group = @intCast(fresh.tokens_per_group),
                                .embeds_bf16 = fresh.gpu_buf.slice(u16)[0 .. fresh.num_tokens * constants.HIDDEN_SIZE],
                            }) catch {};
                        }
                        break :blk fresh;
                    };
                    errdefer enc.deinit(&self.ctx, self.allocator);
                    try vid_list.append(self.allocator, enc);

                    // Exact match to processing_muse_spark.py:164-179
                    var rep: std.ArrayList(u8) = .empty;
                    errdefer rep.deinit(self.allocator);
                    try rep.appendSlice(self.allocator, "<|vid_start|>");
                    for (enc.timestamps, 0..) |ts, g| {
                        if (g > 0) try rep.appendSlice(self.allocator, "<|vid_frame_separator|>");
                        var ts_buf: [64]u8 = undefined;
                        const ts_str = std.fmt.bufPrint(&ts_buf, "Time: {d:.2}s", .{ts}) catch "Time: 0.00s";
                        try rep.appendSlice(self.allocator, ts_str);
                        for (0..enc.tokens_per_group) |_| {
                            try rep.appendSlice(self.allocator, "<|video|>");
                        }
                    }
                    try rep.appendSlice(self.allocator, "<|vid_end|>");
                    try vid_reps.append(self.allocator, try rep.toOwnedSlice(self.allocator));
                },
                .audio => {
                    const cache_key = media_cache_mod.MediaFeatureCache.computeKey(.audio, att.url, fmt_str, det_str);
                    const enc = blk: {
                        if (self.media_cache) |*mc| {
                            if (mc.get(cache_key)) |hit| {
                                const buf = try self.ctx.allocBuf(hit.embeds_bf16.len * 2);
                                errdefer self.ctx.freeBuf(buf);
                                @memcpy(buf.slice(u16)[0..hit.embeds_bf16.len], hit.embeds_bf16);
                                break :blk mm_mod.EncodedMedia{ .gpu_buf = buf, .num_tokens = hit.num_tokens };
                            }
                        }
                        const fresh = try mm.encodeAudio(url_z);
                        errdefer fresh.deinit(&self.ctx);
                        if (self.media_cache) |*mc| {
                            mc.put(cache_key, .{
                                .kind = .audio,
                                .num_tokens = @intCast(fresh.num_tokens),
                                .embeds_bf16 = fresh.gpu_buf.slice(u16)[0 .. fresh.num_tokens * constants.HIDDEN_SIZE],
                            }) catch {};
                        }
                        break :blk fresh;
                    };
                    errdefer enc.deinit(&self.ctx);
                    try aud_list.append(self.allocator, enc);

                    // Exact match to processing_muse_spark.py:187-191
                    var rep: std.ArrayList(u8) = .empty;
                    errdefer rep.deinit(self.allocator);
                    try rep.appendSlice(self.allocator, "<|soft_audio_start|>");
                    for (0..enc.num_tokens) |_| {
                        try rep.appendSlice(self.allocator, "<|audio|>");
                    }
                    try rep.appendSlice(self.allocator, "<|soft_audio_end|>");
                    try aud_reps.append(self.allocator, try rep.toOwnedSlice(self.allocator));
                },
            }
        }

        // Expand placeholders in prompt string in exact order matching processing_muse_spark.py
        var cur_prompt = try self.allocator.dupe(u8, prompt);
        errdefer self.allocator.free(cur_prompt);

        if (img_reps.items.len > 0) {
            const next = try expandPlaceholder(self.allocator, cur_prompt, "<|patch|>", img_reps.items);
            self.allocator.free(cur_prompt);
            cur_prompt = next;
        }
        if (vid_reps.items.len > 0) {
            const next = try expandPlaceholder(self.allocator, cur_prompt, "<|video|>", vid_reps.items);
            self.allocator.free(cur_prompt);
            cur_prompt = next;
        }
        if (aud_reps.items.len > 0) {
            const next = try expandPlaceholder(self.allocator, cur_prompt, "<|audio|>", aud_reps.items);
            self.allocator.free(cur_prompt);
            cur_prompt = next;
        }

        const expanded_tokens = try tok.encode(cur_prompt, self.allocator);
        self.allocator.free(cur_prompt);

        return .{
            .expanded_tokens = expanded_tokens,
            .image_feats = try img_list.toOwnedSlice(self.allocator),
            .video_feats = try vid_list.toOwnedSlice(self.allocator),
            .audio_feats = try aud_list.toOwnedSlice(self.allocator),
        };
    }

    // ========================================================================
    // High-Level Generation Entry Point (Text + All Modalities + Server Callback)
    // ========================================================================

    pub fn generateTokens(
        self: *Engine,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        stop_on_eos: bool,
        on_token_ctx: ?*anyopaque,
        on_token: ?srv.TokenCallback,
    ) !srv.GenerateResult {
        tiger.assertAlways(self.config.rank == 0, "generateTokens on rank 0");
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len >= self.kv.max_ctx) return error.PromptExceedsMaxCtx;

        const t_prefill_start = nowNs();

        // Check ring-safe prefix cache reuse (Lever L9 or P6-L9 Paged RadixCache with multi-slot SWA LRU)
        const neural_spec = self.hasActiveNeuralSpec();
        var prefix_hit: usize = 0;
        var slot_id: u32 = 0;
        var slot_armed = false;
        errdefer if (slot_armed) {
            if (self.paged_mgr) |*pm| pm.invalidateSlot(slot_id);
            if (self.draft_owner_slot == slot_id) {
                self.draft_owner_slot = null;
                if (self.spec) |*sp| sp.resetKv();
            }
        };
        if (self.paged_mgr) |*pm| {
            slot_id = pm.selectBestFreeSlot(prompt_tokens, &.{}, pm.num_slots, self.draft_owner_slot) orelse 0;
            const pt_row = self.pageTableRow(slot_id);
            const multi_slot_draft = if (self.spec) |*sp| sp.num_draft_slots > 1 else false;
            const draft_owner_match = multi_slot_draft or (self.draft_owner_slot == slot_id);
            const draft_spec_opt: ?*const spec_mod.Speculator = if (self.spec) |*sp| sp else null;
            const dc_opt: ?*radix_draft_mod.RadixDraftCache = if (self.draft_cache) |*dc| dc else null;
            slot_armed = true;
            const prep = try pm.prepareSlotWithDraftCache(slot_id, prompt_tokens, &.{}, pt_row, neural_spec, draft_owner_match, draft_spec_opt, dc_opt);
            pm.slots[slot_id].in_use = true;
            prefix_hit = prep.prefix_hit;
            // Immediately restore & unpin any P7-L7 draft pages before other fallible calls
            if (prep.draft_restore_count > 0) {
                try self.restoreDraftPagesFromPrep(slot_id, &prep);
            }
            if (prep.swa_copy_from) |src_slot| {
                try self.clusterCopySwaSlot(src_slot, slot_id);
            }
            if (prefix_hit > 0) {
                try self.clusterSyncPageTable(slot_id, 0, prefix_hit / radix_mod.PAGE_TOKENS);
                self.kv_len = prefix_hit;
                if (self.spec) |*sp| {
                    sp.pld.reset();
                    if (neural_spec) {
                        if (prep.draft_reused) {
                            const s = sp.effectiveSlot(slot_id);
                            sp.slot_ctx_len[s] = prefix_hit;
                            if (s == 0) sp.ctx_len = prefix_hit;
                        } else if (prep.draft_restore_count == 0) {
                            sp.resetSlotKv(slot_id);
                        }
                    }
                }
            } else {
                self.kv_len = 0;
                if (self.spec) |*sp| sp.resetSlotKv(slot_id);
            }
            self.draft_owner_slot = if (neural_spec) slot_id else null;
        } else {
            if (self.config.enable_prefix_cache and !self.cached_had_media and self.cached_tokens.items.len > 0) {
                var valid_kv_len = @min(self.cached_tokens.items.len, self.kv_len);
                if (neural_spec) {
                    if (self.spec) |*sp| valid_kv_len = @min(valid_kv_len, sp.ctx_len);
                }
                const max_common = @min(valid_kv_len, prompt_tokens.len);
                while (prefix_hit < max_common and self.cached_tokens.items[prefix_hit] == prompt_tokens[prefix_hit]) {
                    prefix_hit += 1;
                }
                if (prefix_hit == prompt_tokens.len and prefix_hit > 0) {
                    prefix_hit -= 1; // Always run at least 1 token to produce logits
                }
                // Ring safety invariant for SWA-2048: old prefix window is intact iff
                // kv_len - prefix_hit <= slack AND monotonic swa_valid_start <= win_start
                // (and draft SWA ring intact via Speculator.isPrefixIntact if neural spec active)!
                const kv_slack = self.kv.swa_capacity - constants.SLIDING_WINDOW;
                const draft_slack = spec_mod.DRAFT_KV_CAPACITY - spec_mod.DRAFT_SWA_WINDOW;
                const slack = if (neural_spec) @min(kv_slack, draft_slack) else kv_slack;
                const win_start: usize = if (prefix_hit > constants.SLIDING_WINDOW)
                    (prefix_hit - constants.SLIDING_WINDOW)
                else
                    0;
                if (self.kv_len < prefix_hit or (self.kv_len - prefix_hit) > slack or self.swa_valid_start > win_start) {
                    prefix_hit = 0;
                }
                if (neural_spec and prefix_hit > 0) {
                    if (self.spec) |*sp| {
                        if (!sp.isPrefixIntact(prefix_hit, prompt_tokens.len)) {
                            prefix_hit = 0;
                        }
                    }
                }
            }

            if (prefix_hit == 0) {
                try self.resetKvCluster();
            } else if (self.spec) |*sp| {
                sp.pld.reset();
                if (neural_spec) sp.ctx_len = prefix_hit;
            }
            slot_armed = true;
        }

        if (self.hasActiveSpec()) {
            if (self.spec) |*sp| {
                if (sp.mode == .pld or sp.enable_pld) {
                    try sp.pld.appendTokens(prompt_tokens);
                }
            }
        }

        const draft_tail_start: usize = if (prompt_tokens.len > spec_mod.DRAFT_SWA_WINDOW)
            prompt_tokens.len - spec_mod.DRAFT_SWA_WINDOW
        else
            0;

        const want_decode = max_tokens > 1;
        var peer_topk: [1]kernels_mod.LocalTopKOutput = undefined;
        var pos: usize = prefix_hit;
        while (pos < prompt_tokens.len) {
            const rem = prompt_tokens.len - pos;
            const step = self.pickPrefillStep(rem);
            const is_last = (pos + step == prompt_tokens.len);
            const need_taps = want_decode and neural_spec and (pos + step > draft_tail_start);
            const flags: u32 = (if (is_last) (CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK) else 0) |
                (if (need_taps) CtrlFlags.CAPTURE_TAPS else 0);
            try self.clusterForwardTokensForSlot(
                prompt_tokens[pos .. pos + step],
                pos,
                slot_id,
                flags,
                1,
                if (is_last) peer_topk[0..1] else null,
            );
            if (need_taps) {
                const ov_start = @max(pos, draft_tail_start);
                const row_start = self.draftTapRowStart(step, pos, ov_start);
                const n_ingest = (pos + step) - ov_start;
                try self.clusterDraftIngestForSlot(slot_id, row_start, n_ingest, ov_start);
            }
            pos += step;
        }
        const t_prefill_end = nowNs();

        // Update prefix cache tracking
        self.cached_had_media = false;
        self.cached_tokens.clearRetainingCapacity();
        try self.cached_tokens.appendSlice(self.allocator, prompt_tokens);

        var rng = SplitMix64.init(sampling.seed);
        const local_topk = &self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
        const first_tok = mergeAndSampleToken(
            local_topk,
            if (self.config.world_size == 2) &peer_topk[0] else local_topk,
            sampling,
            &rng,
        );

        const t_decode_start = nowNs();
        const dec = try self.runDecodeLoop(slot_id, first_tok, max_tokens, sampling, stop_on_eos, true, &rng, on_token_ctx, on_token);
        const t_decode_end = nowNs();

        // Commit verified 64-tok blocks to RadixCache (+ save P7-L7 draft pages) & release slot pins (P6-L9)
        if (self.paged_mgr) |*pm| {
            const verified_len = @min(self.cached_tokens.items.len, self.kv_len);
            const pt_row = self.pageTableRow(slot_id);
            _ = try pm.commitBlocks(slot_id, self.cached_tokens.items[0..verified_len], &.{}, pt_row);
            try self.saveDraftPagesForSlot(slot_id, verified_len);
            try pm.finishSlot(slot_id, self.cached_tokens.items[0..verified_len], &.{}, self.kv_len, pt_row);
        }

        return .{
            .prompt_tokens = @intCast(prompt_tokens.len),
            .completion_tokens = dec.gen_count,
            .cached_tokens = @intCast(prefix_hit),
            .prompt_ms = @as(f64, @floatFromInt(t_prefill_end - t_prefill_start)) / 1e6,
            .predicted_ms = @as(f64, @floatFromInt(t_decode_end - t_decode_start)) / 1e6,
            .finish_reason = dec.finish_reason,
        };
    }

    /// Full OpenAI Chat Completions generation handler (handles both pure text and multimodal!).
    pub fn generateRequest(
        self: *Engine,
        req: *const srv.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: srv.TokenCallback,
    ) !srv.GenerateResult {
        const sampling = SamplingParams{
            .temperature = req.temperature,
            .top_p = req.top_p,
            .top_k = req.top_k,
            .seed = req.seed orelse nowNs(),
        };

        if (req.attachments.len == 0) {
            return self.generateTokens(req.prompt_tokens, req.max_tokens, sampling, true, on_token_ctx, on_token);
        }

        // Multimodal path (Image / Video / Audio): encode on Rank 0, expand placeholders, splice embeddings!
        const t_prefill_start = nowNs();
        var enc = try self.encodeMultimodalPrompt(req.prompt, req.attachments);
        defer enc.deinit(&self.ctx, self.allocator);

        const prompt_tokens = enc.expanded_tokens;
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len >= self.kv.max_ctx) return error.PromptExceedsMaxCtx;

        const neural_spec = self.hasActiveNeuralSpec();
        var prefix_hit: usize = 0;
        var slot_id: u32 = 0;

        // Build deterministic SHA-256 AttachmentDigests for P6-L9 multimodal RadixCache
        var media_digests: []radix_mod.AttachmentDigest = &.{};
        defer if (media_digests.len > 0) self.allocator.free(media_digests);

        var slot_armed = false;
        errdefer if (slot_armed) {
            if (self.paged_mgr) |*pm| pm.invalidateSlot(slot_id);
            if (self.draft_owner_slot == slot_id) {
                self.draft_owner_slot = null;
                if (self.spec) |*sp| sp.resetKv();
            }
        };

        if (self.paged_mgr) |*pm| {
            const img_cnts = try self.allocator.alloc(usize, enc.image_feats.len);
            defer self.allocator.free(img_cnts);
            for (enc.image_feats, 0..) |m, idx| img_cnts[idx] = m.num_tokens;
            const vid_cnts = try self.allocator.alloc(usize, enc.video_feats.len);
            defer self.allocator.free(vid_cnts);
            for (enc.video_feats, 0..) |v, idx| vid_cnts[idx] = v.num_tokens;
            const aud_cnts = try self.allocator.alloc(usize, enc.audio_feats.len);
            defer self.allocator.free(aud_cnts);
            for (enc.audio_feats, 0..) |a, idx| aud_cnts[idx] = a.num_tokens;

            media_digests = try computeAttachmentDigests(
                self.allocator,
                prompt_tokens,
                req.attachments,
                img_cnts,
                vid_cnts,
                aud_cnts,
            );

            slot_id = pm.selectBestFreeSlot(prompt_tokens, media_digests, pm.num_slots, self.draft_owner_slot) orelse 0;
            const pt_row = self.pageTableRow(slot_id);
            const multi_slot_draft = if (self.spec) |*sp| sp.num_draft_slots > 1 else false;
            const draft_owner_match = multi_slot_draft or (self.draft_owner_slot == slot_id);
            const draft_spec_opt: ?*const spec_mod.Speculator = if (self.spec) |*sp| sp else null;
            const dc_opt: ?*radix_draft_mod.RadixDraftCache = if (self.draft_cache) |*dc| dc else null;
            slot_armed = true;
            const prep = try pm.prepareSlotWithDraftCache(slot_id, prompt_tokens, media_digests, pt_row, neural_spec, draft_owner_match, draft_spec_opt, dc_opt);
            pm.slots[slot_id].in_use = true;
            prefix_hit = prep.prefix_hit;
            if (prep.draft_restore_count > 0) {
                try self.restoreDraftPagesFromPrep(slot_id, &prep);
            }
            if (prep.swa_copy_from) |src_slot| {
                try self.clusterCopySwaSlot(src_slot, slot_id);
            }
            if (prefix_hit > 0) {
                try self.clusterSyncPageTable(slot_id, 0, prefix_hit / radix_mod.PAGE_TOKENS);
                self.kv_len = prefix_hit;
                if (self.spec) |*sp| {
                    sp.pld.reset();
                    if (neural_spec) {
                        if (prep.draft_reused) {
                            const s = sp.effectiveSlot(slot_id);
                            sp.slot_ctx_len[s] = prefix_hit;
                            if (s == 0) sp.ctx_len = prefix_hit;
                        } else if (prep.draft_restore_count == 0) {
                            sp.resetSlotKv(slot_id);
                        }
                    }
                }
            } else {
                self.kv_len = 0;
                if (self.spec) |*sp| sp.resetSlotKv(slot_id);
            }
            self.draft_owner_slot = if (neural_spec) slot_id else null;
        } else {
            try self.resetKvCluster();
            self.cached_had_media = true;
            slot_armed = true;
        }

        if (self.hasActiveSpec()) {
            if (self.spec) |*sp| {
                if (sp.mode == .pld or sp.enable_pld) {
                    try sp.pld.appendTokens(prompt_tokens);
                }
            }
        }
        const draft_tail_start: usize = if (prompt_tokens.len > spec_mod.DRAFT_SWA_WINDOW)
            prompt_tokens.len - spec_mod.DRAFT_SWA_WINDOW
        else
            0;

        // Flatten pointers across multiple attachments of each modality, advancing past `prefix_hit`
        var img_att_idx: usize = 0;
        var img_tok_idx: usize = 0;
        var vid_att_idx: usize = 0;
        var vid_tok_idx: usize = 0;
        var aud_att_idx: usize = 0;
        var aud_tok_idx: usize = 0;
        for (prompt_tokens[0..prefix_hit]) |tid| {
            if (tid == constants.IMAGE_TOKEN_ID) {
                while (img_att_idx < enc.image_feats.len and img_tok_idx >= enc.image_feats[img_att_idx].num_tokens) {
                    img_att_idx += 1;
                    img_tok_idx = 0;
                }
                img_tok_idx += 1;
            } else if (tid == constants.VIDEO_TOKEN_ID) {
                while (vid_att_idx < enc.video_feats.len and vid_tok_idx >= enc.video_feats[vid_att_idx].num_tokens) {
                    vid_att_idx += 1;
                    vid_tok_idx = 0;
                }
                vid_tok_idx += 1;
            } else if (tid == constants.AUDIO_TOKEN_ID) {
                while (aud_att_idx < enc.audio_feats.len and aud_tok_idx >= enc.audio_feats[aud_att_idx].num_tokens) {
                    aud_att_idx += 1;
                    aud_tok_idx = 0;
                }
                aud_tok_idx += 1;
            }
        }

        const want_decode = req.max_tokens > 1;
        var peer_topk: [1]kernels_mod.LocalTopKOutput = undefined;
        var pos: usize = prefix_hit;
        while (pos < prompt_tokens.len) {
            const rem = prompt_tokens.len - pos;
            const step = self.pickPrefillStep(rem);
            const chunk_toks = prompt_tokens[pos .. pos + step];
            const is_last = (pos + step == prompt_tokens.len);
            const need_taps = want_decode and neural_spec and (pos + step > draft_tail_start);
            const flags: u32 = (if (is_last) (CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK) else 0) |
                (if (need_taps) CtrlFlags.CAPTURE_TAPS else 0);

            // Check if this chunk contains any modality placeholder tokens
            var chunk_has_media = false;
            for (chunk_toks) |tid| {
                if (tid == constants.IMAGE_TOKEN_ID or tid == constants.VIDEO_TOKEN_ID or tid == constants.AUDIO_TOKEN_ID) {
                    chunk_has_media = true;
                    break;
                }
            }

            if (!chunk_has_media) {
                try self.clusterForwardTokensForSlot(chunk_toks, pos, slot_id, flags, 1, if (is_last) peer_topk[0..1] else null);
            } else {
                // 1. Compute normalized text embeddings on Rank 0 GPU into scratch.h_a (FP32)
                @memcpy(self.scratch.token_ids.asSlice(u32)[0..step], chunk_toks);
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.kernels.dispatchEmbedTokensNorm(
                    &self.ctx,
                    self.scratch.token_ids.gpu_addr,
                    self.weights.embed_tokens.gpu_addr,
                    self.scratch.dummy_zero.gpu_addr,
                    self.scratch.h_a.gpu_addr,
                    self.scratch.norm_buf.gpu_addr,
                    .{ .B = @intCast(step), .D = @intCast(constants.HIDDEN_SIZE), .do_pre_norm = 0 },
                );
                self.ctx.encEnd();
                try self.ctx.submitAndWaitFast();

                // 2. Pack BF16 into scratch.branch_buf while splicing encoded media rows in exact order
                const H = constants.HIDDEN_SIZE;
                const h_f32 = self.scratch.h_a.asConstSlice(f32);
                const dst_bf16 = self.scratch.branch_buf.asSlice(u16);

                for (chunk_toks, 0..) |tid, b| {
                    const row_dst = dst_bf16[b * H .. (b + 1) * H];
                    if (tid == constants.IMAGE_TOKEN_ID) {
                        while (img_att_idx < enc.image_feats.len and img_tok_idx >= enc.image_feats[img_att_idx].num_tokens) {
                            img_att_idx += 1;
                            img_tok_idx = 0;
                        }
                        if (img_att_idx >= enc.image_feats.len) return error.ModalityFeatureCountMismatch;
                        const src = enc.image_feats[img_att_idx].gpu_buf.slice(u16)[img_tok_idx * H .. (img_tok_idx + 1) * H];
                        @memcpy(row_dst, src);
                        img_tok_idx += 1;
                    } else if (tid == constants.VIDEO_TOKEN_ID) {
                        while (vid_att_idx < enc.video_feats.len and vid_tok_idx >= enc.video_feats[vid_att_idx].num_tokens) {
                            vid_att_idx += 1;
                            vid_tok_idx = 0;
                        }
                        if (vid_att_idx >= enc.video_feats.len) return error.ModalityFeatureCountMismatch;
                        const src = enc.video_feats[vid_att_idx].gpu_buf.slice(u16)[vid_tok_idx * H .. (vid_tok_idx + 1) * H];
                        @memcpy(row_dst, src);
                        vid_tok_idx += 1;
                    } else if (tid == constants.AUDIO_TOKEN_ID) {
                        while (aud_att_idx < enc.audio_feats.len and aud_tok_idx >= enc.audio_feats[aud_att_idx].num_tokens) {
                            aud_att_idx += 1;
                            aud_tok_idx = 0;
                        }
                        if (aud_att_idx >= enc.audio_feats.len) return error.ModalityFeatureCountMismatch;
                        const src = enc.audio_feats[aud_att_idx].gpu_buf.slice(u16)[aud_tok_idx * H .. (aud_tok_idx + 1) * H];
                        @memcpy(row_dst, src);
                        aud_tok_idx += 1;
                    } else {
                        const row_src = h_f32[b * H .. (b + 1) * H];
                        for (0..H) |d| {
                            row_dst[d] = weights_mod.f32ToBf16(row_src[d]);
                        }
                    }
                }

                // 3. Broadcast spliced embeddings & run chunk across both ranks!
                try self.clusterForwardEmbedsForSlot(step, pos, slot_id, flags, 1, if (is_last) peer_topk[0..1] else null);
            }
            if (need_taps) {
                const ov_start = @max(pos, draft_tail_start);
                const row_start = self.draftTapRowStart(step, pos, ov_start);
                const n_ingest = (pos + step) - ov_start;
                try self.clusterDraftIngestForSlot(slot_id, row_start, n_ingest, ov_start);
            }
            pos += step;
        }
        const t_prefill_end = nowNs();

        // Decode loop (identical to text, including full speculative decoding!)
        if (self.paged_mgr != null) {
            self.cached_tokens.clearRetainingCapacity();
            try self.cached_tokens.appendSlice(self.allocator, prompt_tokens);
        }
        var rng = SplitMix64.init(sampling.seed);
        const local_topk = &self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
        const first_tok = mergeAndSampleToken(
            local_topk,
            if (self.config.world_size == 2) &peer_topk[0] else local_topk,
            sampling,
            &rng,
        );

        const t_decode_start = nowNs();
        const track_toks = (self.paged_mgr != null);
        const dec = try self.runDecodeLoop(slot_id, first_tok, req.max_tokens, sampling, true, track_toks, &rng, on_token_ctx, on_token);
        const t_decode_end = nowNs();

        if (self.paged_mgr) |*pm| {
            const verified_len = @min(self.cached_tokens.items.len, self.kv_len);
            const pt_row = self.pageTableRow(slot_id);
            _ = try pm.commitBlocks(slot_id, self.cached_tokens.items[0..verified_len], media_digests, pt_row);
            try self.saveDraftPagesForSlot(slot_id, verified_len);
            try pm.finishSlot(slot_id, self.cached_tokens.items[0..verified_len], media_digests, self.kv_len, pt_row);
        }

        return .{
            .prompt_tokens = @intCast(prompt_tokens.len),
            .completion_tokens = dec.gen_count,
            .cached_tokens = @intCast(prefix_hit),
            .prompt_ms = @as(f64, @floatFromInt(t_prefill_end - t_prefill_start)) / 1e6,
            .predicted_ms = @as(f64, @floatFromInt(t_decode_end - t_decode_start)) / 1e6,
            .finish_reason = dec.finish_reason,
        };
    }

    /// Adapter matching `server.EngineCallbacks.generate_fn`.
    pub fn serverGenerateCallback(
        ctx_ptr: ?*anyopaque,
        req: *const srv.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: srv.TokenCallback,
    ) anyerror!srv.GenerateResult {
        const self: *Engine = @ptrCast(@alignCast(ctx_ptr.?));
        return self.generateRequest(req, on_token_ctx, on_token);
    }
};

// ============================================================================
// Phase 6B-1 Lever P6-L10a: Continuous Batching Scheduler (`--max-batch 1..4`)
// ============================================================================

/// Thread-safe per-request token ring channel bridging an HTTP worker thread and
/// the single GPU scheduler thread. Zero GPU blocking during TCP/SSE flushes!
pub const BatchJob = struct {
    pub const RING_CAP: usize = 64;

    req: *const srv.GenerateRequest,
    on_token_ctx: ?*anyopaque,
    on_token: srv.TokenCallback,

    mu: srv.SyncMutex = .{},
    cv: srv.SyncCond = .{},
    ring: [RING_CAP]u32 = undefined,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,

    aborted: bool = false,
    done: bool = false,
    result: srv.GenerateResult = .{},
    err: ?anyerror = null,

    /// Called by the GPU scheduler thread to enqueue a generated token.
    /// Returns `false` if the HTTP thread aborted (stop sequence or client disconnect).
    pub fn pushToken(self: *BatchJob, tok: u32) bool {
        self.mu.lock();
        defer self.mu.unlock();
        while (self.count == RING_CAP and !self.aborted) {
            self.cv.wait(&self.mu);
        }
        if (self.aborted) return false;
        self.ring[self.tail] = tok;
        self.tail = (self.tail + 1) % RING_CAP;
        self.count += 1;
        self.cv.signal();
        return true;
    }

    /// Marks the job finished (success or error) and wakes the waiting HTTP thread.
    pub fn finish(self: *BatchJob, res: srv.GenerateResult, err_opt: ?anyerror) void {
        self.mu.lock();
        self.result = res;
        self.err = err_opt;
        self.done = true;
        self.cv.broadcast();
        self.mu.unlock();
    }

    pub fn isAborted(self: *BatchJob) bool {
        self.mu.lock();
        const a = self.aborted;
        self.mu.unlock();
        return a;
    }

    /// Called by the HTTP worker thread: drains generated tokens into `on_token` until `done`.
    pub fn drainUntilDone(self: *BatchJob) anyerror!srv.GenerateResult {
        var local_buf: [RING_CAP]u32 = undefined;
        var aborted_local = false;

        while (true) {
            self.mu.lock();
            while (self.count == 0 and !self.done) {
                self.cv.wait(&self.mu);
            }
            const n = self.count;
            for (0..n) |i| {
                local_buf[i] = self.ring[self.head];
                self.head = (self.head + 1) % RING_CAP;
            }
            self.count = 0;
            if (n > 0) self.cv.signal();
            const is_finished = self.done;
            const res = self.result;
            const err_opt = self.err;
            self.mu.unlock();

            if (n > 0 and !aborted_local) {
                for (local_buf[0..n]) |tok| {
                    if (!self.on_token(self.on_token_ctx, tok)) {
                        aborted_local = true;
                        self.mu.lock();
                        self.aborted = true;
                        self.cv.broadcast();
                        self.mu.unlock();
                        break;
                    }
                }
            }

            if (is_finished) {
                if (err_opt) |e| return e;
                return res;
            }
        }
    }
};

const SlotPhase = enum {
    prefilling,
    decoding,
};

const ActiveSlot = struct {
    job: *BatchJob,
    slot_id: u32,
    prompt_tokens: []const u32,
    media_digests: []radix_mod.AttachmentDigest = &.{},
    enc_media: ?EncodedAttachments = null,
    img_att_idx: usize = 0,
    img_tok_idx: usize = 0,
    vid_att_idx: usize = 0,
    vid_tok_idx: usize = 0,
    aud_att_idx: usize = 0,
    aud_tok_idx: usize = 0,

    prefill_pos: usize = 0,
    prefix_hit: usize = 0,
    t_prefill_start: u64 = 0,
    t_prefill_end: u64 = 0,
    t_decode_start: u64 = 0,

    phase: SlotPhase = .prefilling,
    kv_len: usize = 0,
    verified_tokens: std.ArrayList(u32) = .empty,
    next_tok: u32 = 0,
    gen_count: u32 = 0,
    sampling: SamplingParams = .{},
    rng: SplitMix64 = SplitMix64.init(42),
    finish_reason: srv.FinishReason = .length,

    fn deinitResources(self: *ActiveSlot, ctx: *metal.Context, allocator: Allocator) void {
        self.verified_tokens.deinit(allocator);
        if (self.media_digests.len > 0) allocator.free(self.media_digests);
        if (self.enc_media) |*em| em.deinit(ctx, allocator);
    }
};

/// Single-GPU-thread continuous batching scheduler (P6-L10a):
/// - Admits up to `max_batch` (1..4) concurrent HTTP requests into paged KV slots (`RadixCache`).
/// - Interleaves chunked prefill (`--chunk`) with batched decode steps so no request starves.
/// - Dynamically delegates single-active-user decode to `DFlash2`/`PLD` speculative decoding,
///   switching seamlessly to `B=2..4` batched decode (`clusterForwardBatchedDecode`) under load.
pub const EngineBatchScheduler = struct {
    allocator: Allocator,
    eng: *Engine,
    max_batch: usize,
    mu: srv.SyncMutex = .{},
    cv: srv.SyncCond = .{},
    pending: std.ArrayList(*BatchJob) = .empty,
    stopped: bool = false,
    thread: ?std.Thread = null,

    active: [MAX_BATCH_SLOTS]?ActiveSlot = @splat(null),
    active_count: usize = 0,
    draft_owner_slot: ?u32 = null,
    pld_owner_slot: ?u32 = null,
    prefill_rr_cursor: usize = 0,

    pub fn init(allocator: Allocator, eng: *Engine) !EngineBatchScheduler {
        tiger.assertAlways(eng.config.rank == 0, "EngineBatchScheduler runs on rank 0");
        tiger.assertAlways(eng.paged_mgr != null, "EngineBatchScheduler requires paged KV (--paged-kv / --max-batch > 1)");
        const mb: usize = @intCast(@min(@max(eng.config.max_batch, 1), MAX_BATCH_SLOTS));
        return .{
            .allocator = allocator,
            .eng = eng,
            .max_batch = mb,
        };
    }

    pub fn start(self: *EngineBatchScheduler) !void {
        tiger.assertAlways(self.thread == null, "EngineBatchScheduler already started");
        self.thread = try std.Thread.spawn(.{}, schedulerThreadMain, .{self});
    }

    pub fn stopAndJoin(self: *EngineBatchScheduler) void {
        self.mu.lock();
        self.stopped = true;
        self.cv.broadcast();
        self.mu.unlock();
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
    }

    pub fn deinit(self: *EngineBatchScheduler) void {
        self.stopAndJoin();
        self.pending.deinit(self.allocator);
    }

    pub fn submitAndWait(
        self: *EngineBatchScheduler,
        req: *const srv.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: srv.TokenCallback,
    ) anyerror!srv.GenerateResult {
        var job = BatchJob{
            .req = req,
            .on_token_ctx = on_token_ctx,
            .on_token = on_token,
        };

        self.mu.lock();
        if (self.stopped) {
            self.mu.unlock();
            return error.ServerStopped;
        }
        self.pending.append(self.allocator, &job) catch |err| {
            self.mu.unlock();
            return err;
        };
        self.cv.signal();
        self.mu.unlock();

        return job.drainUntilDone();
    }

    pub fn serverGenerateCallback(
        ctx_ptr: ?*anyopaque,
        req: *const srv.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: srv.TokenCallback,
    ) anyerror!srv.GenerateResult {
        const self: *EngineBatchScheduler = @ptrCast(@alignCast(ctx_ptr.?));
        return self.submitAndWait(req, on_token_ctx, on_token);
    }

    fn schedulerThreadMain(self: *EngineBatchScheduler) void {
        metal.setQosInteractive();
        self.schedulerLoop();
    }

    fn schedulerLoop(self: *EngineBatchScheduler) void {
        while (true) {
            // 1. Admit pending jobs into any free slots (or sleep if completely idle)
            self.admitPendingSlots();

            if (self.active_count == 0) {
                self.mu.lock();
                while (self.pending.items.len == 0 and !self.stopped) {
                    self.cv.wait(&self.mu);
                }
                const should_exit = self.stopped and self.pending.items.len == 0;
                self.mu.unlock();
                if (should_exit) break;
                continue;
            }

            // 2. Reap any slots aborted by client disconnect / stop sequence
            for (0..self.max_batch) |s| {
                if (self.active[s]) |*slot| {
                    if (slot.job.isAborted()) {
                        slot.finish_reason = .aborted;
                        self.completeSlot(@intCast(s), null);
                    }
                }
            }
            if (self.active_count == 0) continue;

            // 3. Interleaved chunked prefill: step ONE prefill chunk (round-robin across prefilling slots)
            if (self.pickPrefillingSlot()) |p_slot_id| {
                self.stepPrefillChunk(p_slot_id);
            }

            // 4. Decode step across all currently decoding slots
            self.stepDecodeAll();
        }

        // Fail any jobs queued during teardown so no HTTP thread blocks
        self.mu.lock();
        for (self.pending.items) |job| {
            job.finish(.{}, error.ServerStopped);
        }
        self.pending.clearRetainingCapacity();
        self.mu.unlock();
    }

    fn admitPendingSlots(self: *EngineBatchScheduler) void {
        while (self.active_count < self.max_batch) {
            self.mu.lock();
            if (self.pending.items.len == 0 or self.stopped) {
                self.mu.unlock();
                break;
            }
            const job = self.pending.orderedRemove(0);
            self.mu.unlock();

            self.admitJob(job) catch |err| {
                job.finish(.{}, err);
            };
        }
    }

    fn admitJob(self: *EngineBatchScheduler, job: *BatchJob) !void {
        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        const req = job.req;
        const t0 = nowNs();

        // Move 37 R2: Wake Rank-1 GPU + pre-warm Layer-0 SLC on idle wakeup (eliminates SSH DVFS cold start!)
        if (self.active_count == 0 and req.attachments.len == 0) {
            eng.clusterWarmRank1Gpu(2);
        }

        var slot = ActiveSlot{
            .job = job,
            .slot_id = 0,
            .prompt_tokens = req.prompt_tokens,
            .t_prefill_start = t0,
            .sampling = .{
                .temperature = req.temperature,
                .top_p = req.top_p,
                .top_k = req.top_k,
                .seed = req.seed orelse nowNs(),
            },
        };
        slot.rng = SplitMix64.init(slot.sampling.seed);
        errdefer slot.deinitResources(&eng.ctx, self.allocator);

        // Encode multimodal attachments & validate prompt BEFORE selecting or mutating any KV slot
        // so that (1) `selectBestFreeSlot` sees the real expanded tokens + SHA-256 `media_digests`
        // for zero-copy multimodal slot reuse, and (2) invalid prompts / media never clobber warm slots.
        if (req.attachments.len > 0) {
            // Wake Rank-1 GPU + pre-warm Layer-0 SLC while Rank 0 encodes Vision/Audio attachments!
            eng.clusterWarmRank1Gpu(4);
            var enc = try eng.encodeMultimodalPrompt(req.prompt, req.attachments);
            errdefer enc.deinit(&eng.ctx, self.allocator);
            const img_cnts = try self.allocator.alloc(usize, enc.image_feats.len);
            defer self.allocator.free(img_cnts);
            for (enc.image_feats, 0..) |m, idx| img_cnts[idx] = m.num_tokens;
            const vid_cnts = try self.allocator.alloc(usize, enc.video_feats.len);
            defer self.allocator.free(vid_cnts);
            for (enc.video_feats, 0..) |v, idx| vid_cnts[idx] = v.num_tokens;
            const aud_cnts = try self.allocator.alloc(usize, enc.audio_feats.len);
            defer self.allocator.free(aud_cnts);
            for (enc.audio_feats, 0..) |a, idx| aud_cnts[idx] = a.num_tokens;

            slot.media_digests = try computeAttachmentDigests(
                self.allocator,
                enc.expanded_tokens,
                req.attachments,
                img_cnts,
                vid_cnts,
                aud_cnts,
            );
            slot.prompt_tokens = enc.expanded_tokens;
            slot.enc_media = enc;
        }

        if (slot.prompt_tokens.len == 0) return error.EmptyPrompt;
        if (slot.prompt_tokens.len >= eng.kv.max_ctx) return error.PromptExceedsMaxCtx;

        const slot_id = pm.selectBestFreeSlot(
            slot.prompt_tokens,
            slot.media_digests,
            self.max_batch,
            self.draft_owner_slot,
        ) orelse blk: {
            var fallback: u32 = 0;
            for (0..self.max_batch) |s| {
                if (self.active[s] == null) {
                    fallback = @intCast(s);
                    break;
                }
            }
            break :blk fallback;
        };
        slot.slot_id = slot_id;

        errdefer {
            pm.invalidateSlot(slot_id);
            if (self.draft_owner_slot == slot_id) {
                self.draft_owner_slot = null;
                if (eng.spec) |*sp| sp.resetKv();
            }
            if (self.pld_owner_slot == slot_id) {
                self.pld_owner_slot = null;
            }
        }

        // Check if this slot will run solo or with P7-L4 per-slot neural speculation
        const will_be_solo = (self.active_count == 0);
        const per_slot_neural = eng.config.batched_spec and eng.hasActiveNeuralSpec() and
            (if (eng.spec) |*sp| sp.mode == .dflash2 and sp.num_draft_slots >= self.max_batch else false);
        const neural_active = (will_be_solo or per_slot_neural) and eng.hasActiveNeuralSpec();
        const multi_slot_draft = if (eng.spec) |*sp| sp.num_draft_slots > 1 else false;
        const draft_owner_match = multi_slot_draft or (self.draft_owner_slot == slot_id);
        const draft_spec_opt: ?*const spec_mod.Speculator = if (eng.spec) |*sp| sp else null;
        const dc_opt: ?*radix_draft_mod.RadixDraftCache = if (eng.draft_cache) |*dc| dc else null;

        const pt_row = eng.pageTableRow(slot_id);
        const prep = try pm.prepareSlotWithDraftCache(
            slot_id,
            slot.prompt_tokens,
            slot.media_digests,
            pt_row,
            neural_active,
            draft_owner_match,
            draft_spec_opt,
            dc_opt,
        );
        slot.prefix_hit = prep.prefix_hit;
        slot.prefill_pos = prep.prefix_hit;
        slot.kv_len = prep.prefix_hit;
        pm.slots[slot_id].in_use = true;

        // Immediately restore & unpin any P7-L7 draft pages before any other fallible call
        if (prep.draft_restore_count > 0) {
            try eng.restoreDraftPagesFromPrep(slot_id, &prep);
        }
        if (prep.swa_copy_from) |src_slot| {
            try eng.clusterCopySwaSlot(src_slot, slot_id);
        }
        if (slot.prefix_hit > 0) {
            try eng.clusterSyncPageTable(slot_id, 0, slot.prefix_hit / radix_mod.PAGE_TOKENS);
            try slot.verified_tokens.appendSlice(self.allocator, slot.prompt_tokens[0..slot.prefix_hit]);
            if (slot.enc_media) |*em| {
                for (slot.prompt_tokens[0..slot.prefix_hit]) |tid| {
                    if (tid == constants.IMAGE_TOKEN_ID) {
                        while (slot.img_att_idx < em.image_feats.len and slot.img_tok_idx >= em.image_feats[slot.img_att_idx].num_tokens) {
                            slot.img_att_idx += 1;
                            slot.img_tok_idx = 0;
                        }
                        slot.img_tok_idx += 1;
                    } else if (tid == constants.VIDEO_TOKEN_ID) {
                        while (slot.vid_att_idx < em.video_feats.len and slot.vid_tok_idx >= em.video_feats[slot.vid_att_idx].num_tokens) {
                            slot.vid_att_idx += 1;
                            slot.vid_tok_idx = 0;
                        }
                        slot.vid_tok_idx += 1;
                    } else if (tid == constants.AUDIO_TOKEN_ID) {
                        while (slot.aud_att_idx < em.audio_feats.len and slot.aud_tok_idx >= em.audio_feats[slot.aud_att_idx].num_tokens) {
                            slot.aud_att_idx += 1;
                            slot.aud_tok_idx = 0;
                        }
                        slot.aud_tok_idx += 1;
                    }
                }
            }
        }

        if ((will_be_solo or per_slot_neural) and eng.hasActiveSpec()) {
            if (eng.spec) |*sp| {
                // Reset/rewind neural draft KV BEFORE populating `sp.pld`
                if (eng.hasActiveNeuralSpec()) {
                    if (prep.draft_reused and slot.prefix_hit > 0) {
                        const s = sp.effectiveSlot(slot_id);
                        sp.slot_ctx_len[s] = slot.prefix_hit;
                        if (s == 0) sp.ctx_len = slot.prefix_hit;
                    } else if (prep.draft_restore_count == 0) {
                        sp.resetSlotKv(slot_id);
                    }
                    if (will_be_solo) self.draft_owner_slot = slot_id;
                }
                if (will_be_solo) {
                    sp.pld.reset();
                    self.pld_owner_slot = null;
                    if (sp.mode == .pld or sp.enable_pld) {
                        try sp.pld.appendTokens(slot.prompt_tokens);
                        self.pld_owner_slot = slot_id;
                    }
                } else {
                    self.pld_owner_slot = null;
                }
            }
        } else {
            self.draft_owner_slot = null;
            self.pld_owner_slot = null;
            if (eng.spec) |*sp| sp.resetSlotKv(slot_id);
        }

        self.active[slot_id] = slot;
        self.active_count += 1;
    }

    fn pickPrefillingSlot(self: *EngineBatchScheduler) ?u32 {
        for (0..self.max_batch) |offset| {
            const idx = (self.prefill_rr_cursor + offset) % self.max_batch;
            if (self.active[idx]) |*slot| {
                if (slot.phase == .prefilling) {
                    self.prefill_rr_cursor = (idx + 1) % self.max_batch;
                    return @intCast(idx);
                }
            }
        }
        return null;
    }

    fn stepPrefillChunk(self: *EngineBatchScheduler, slot_id: u32) void {
        self.stepPrefillChunkInner(slot_id) catch |err| {
            self.completeSlot(slot_id, err);
        };
    }

    fn stepPrefillChunkInner(self: *EngineBatchScheduler, slot_id: u32) !void {
        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        const slot = &(self.active[slot_id] orelse return);

        const pos = slot.prefill_pos;
        const rem = slot.prompt_tokens.len - pos;
        const step = eng.pickPrefillStep(rem);
        const chunk_toks = slot.prompt_tokens[pos .. pos + step];
        const is_last = (pos + step == slot.prompt_tokens.len);

        const draft_tail_start: usize = if (slot.prompt_tokens.len > spec_mod.DRAFT_SWA_WINDOW)
            slot.prompt_tokens.len - spec_mod.DRAFT_SWA_WINDOW
        else
            0;
        const per_slot_neural = eng.config.batched_spec and eng.hasActiveNeuralSpec() and
            (if (eng.spec) |*sp| sp.mode == .dflash2 and sp.num_draft_slots >= self.max_batch else false);
        const want_decode = slot.job.req.max_tokens > 1;
        const need_taps = want_decode and (self.draft_owner_slot == slot_id or per_slot_neural) and eng.hasActiveNeuralSpec() and (pos + step > draft_tail_start);
        const flags: u32 = (if (is_last) (CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK) else 0) |
            (if (need_taps) CtrlFlags.CAPTURE_TAPS else 0);

        var chunk_has_media = false;
        if (slot.enc_media != null) {
            for (chunk_toks) |tid| {
                if (tid == constants.IMAGE_TOKEN_ID or tid == constants.VIDEO_TOKEN_ID or tid == constants.AUDIO_TOKEN_ID) {
                    chunk_has_media = true;
                    break;
                }
            }
        }

        var peer_topk: [1]kernels_mod.LocalTopKOutput = undefined;
        if (!chunk_has_media) {
            try eng.clusterForwardTokensForSlot(chunk_toks, pos, slot_id, flags, 1, if (is_last) peer_topk[0..1] else null);
        } else {
            const em = &slot.enc_media.?;
            @memcpy(eng.scratch.token_ids.asSlice(u32)[0..step], chunk_toks);
            try eng.ctx.cmdBegin();
            try eng.ctx.encBegin();
            eng.kernels.dispatchEmbedTokensNorm(
                &eng.ctx,
                eng.scratch.token_ids.gpu_addr,
                eng.weights.embed_tokens.gpu_addr,
                eng.scratch.dummy_zero.gpu_addr,
                eng.scratch.h_a.gpu_addr,
                eng.scratch.norm_buf.gpu_addr,
                .{ .B = @intCast(step), .D = @intCast(constants.HIDDEN_SIZE), .do_pre_norm = 0 },
            );
            eng.ctx.encEnd();
            try eng.ctx.submitAndWaitFast();

            const H = constants.HIDDEN_SIZE;
            const h_f32 = eng.scratch.h_a.asConstSlice(f32);
            const dst_bf16 = eng.scratch.branch_buf.asSlice(u16);
            for (chunk_toks, 0..) |tid, b| {
                const row_dst = dst_bf16[b * H .. (b + 1) * H];
                if (tid == constants.IMAGE_TOKEN_ID) {
                    while (slot.img_att_idx < em.image_feats.len and slot.img_tok_idx >= em.image_feats[slot.img_att_idx].num_tokens) {
                        slot.img_att_idx += 1;
                        slot.img_tok_idx = 0;
                    }
                    if (slot.img_att_idx >= em.image_feats.len) return error.ModalityFeatureCountMismatch;
                    @memcpy(row_dst, em.image_feats[slot.img_att_idx].gpu_buf.slice(u16)[slot.img_tok_idx * H .. (slot.img_tok_idx + 1) * H]);
                    slot.img_tok_idx += 1;
                } else if (tid == constants.VIDEO_TOKEN_ID) {
                    while (slot.vid_att_idx < em.video_feats.len and slot.vid_tok_idx >= em.video_feats[slot.vid_att_idx].num_tokens) {
                        slot.vid_att_idx += 1;
                        slot.vid_tok_idx = 0;
                    }
                    if (slot.vid_att_idx >= em.video_feats.len) return error.ModalityFeatureCountMismatch;
                    @memcpy(row_dst, em.video_feats[slot.vid_att_idx].gpu_buf.slice(u16)[slot.vid_tok_idx * H .. (slot.vid_tok_idx + 1) * H]);
                    slot.vid_tok_idx += 1;
                } else if (tid == constants.AUDIO_TOKEN_ID) {
                    while (slot.aud_att_idx < em.audio_feats.len and slot.aud_tok_idx >= em.audio_feats[slot.aud_att_idx].num_tokens) {
                        slot.aud_att_idx += 1;
                        slot.aud_tok_idx = 0;
                    }
                    if (slot.aud_att_idx >= em.audio_feats.len) return error.ModalityFeatureCountMismatch;
                    @memcpy(row_dst, em.audio_feats[slot.aud_att_idx].gpu_buf.slice(u16)[slot.aud_tok_idx * H .. (slot.aud_tok_idx + 1) * H]);
                    slot.aud_tok_idx += 1;
                } else {
                    const row_src = h_f32[b * H .. (b + 1) * H];
                    for (0..H) |d| row_dst[d] = weights_mod.f32ToBf16(row_src[d]);
                }
            }
            try eng.clusterForwardEmbedsForSlot(step, pos, slot_id, flags, 1, if (is_last) peer_topk[0..1] else null);
        }

        // P14-L1b: Only run DFlash2 ingest inline for non-final chunks (before next chunk overwrites tap_buf).
        // On the final chunk, stream Token #1 FIRST so HTTP TTFT is not blocked by ~200-350 ms draft ingest!
        if (need_taps and !is_last) {
            const ov_start = @max(pos, draft_tail_start);
            const row_start = eng.draftTapRowStart(step, pos, ov_start);
            const n_ingest = (pos + step) - ov_start;
            try eng.clusterDraftIngestForSlot(slot_id, row_start, n_ingest, ov_start);
        }

        slot.prefill_pos = pos + step;
        slot.kv_len = slot.prefill_pos;
        try slot.verified_tokens.appendSlice(self.allocator, chunk_toks);

        if (is_last) {
            slot.t_prefill_end = nowNs();
            slot.t_decode_start = slot.t_prefill_end;

            // Emit Token #1 immediately before RadixCache sync & deferred DFlash2 ingest!
            var continue_decode = true;
            if (slot.job.req.max_tokens == 0) {
                slot.gen_count = 0;
                slot.finish_reason = .length;
                continue_decode = false;
            } else {
                const local_topk = &eng.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
                const first_tok = mergeAndSampleToken(
                    local_topk,
                    if (eng.config.world_size == 2) &peer_topk[0] else local_topk,
                    slot.sampling,
                    &slot.rng,
                );
                slot.next_tok = first_tok;
                slot.gen_count = 1;
                const pushed = slot.job.pushToken(first_tok);
                if (!pushed) {
                    slot.finish_reason = if (ct.isStopToken(first_tok)) .stop else .aborted;
                    continue_decode = false;
                } else if (ct.isStopToken(first_tok)) {
                    slot.finish_reason = .stop;
                    continue_decode = false;
                } else if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                    slot.finish_reason = .length;
                    continue_decode = false;
                }
            }

            // Publish completed 64-tok prompt blocks into RadixCache immediately!
            const pt_row = eng.pageTableRow(slot_id);
            const changed = try pm.commitBlocks(slot_id, slot.verified_tokens.items, slot.media_digests, pt_row);
            if (changed) {
                const n_pages = slot.verified_tokens.items.len / radix_mod.PAGE_TOKENS;
                try eng.clusterSyncPageTable(slot_id, 0, n_pages);
            }
            pm.slots[slot_id].tokens.clearRetainingCapacity();
            try pm.slots[slot_id].tokens.appendSlice(self.allocator, slot.verified_tokens.items);
            pm.slots[slot_id].media_digests.clearRetainingCapacity();
            try pm.slots[slot_id].media_digests.appendSlice(self.allocator, slot.media_digests);
            pm.slots[slot_id].kv_len = slot.kv_len;

            if (!continue_decode) {
                self.completeSlot(slot_id, null);
                return;
            }

            // Deferred post-Token-1 DFlash2 context ingest (tap_buf is still untouched!) + RadixDraftCache save
            if (need_taps) {
                const ov_start = @max(pos, draft_tail_start);
                const row_start = eng.draftTapRowStart(step, pos, ov_start);
                const n_ingest = (pos + step) - ov_start;
                try eng.clusterDraftIngestForSlot(slot_id, row_start, n_ingest, ov_start);
                try eng.saveDraftPagesForSlot(slot_id, slot.verified_tokens.items.len);
            }
            slot.phase = .decoding;
        }
    }

    fn stepDecodeAll(self: *EngineBatchScheduler) void {
        var dec_slots: [MAX_BATCH_SLOTS]u32 = undefined;
        var B_dec: usize = 0;
        for (0..self.max_batch) |s| {
            if (self.active[s]) |*slot| {
                if (slot.phase == .decoding) {
                    dec_slots[B_dec] = @intCast(s);
                    B_dec += 1;
                }
            }
        }
        if (B_dec == 0) return;

        // Check if single-user speculative decoding fast-path is eligible (active==1 & queue empty)
        self.mu.lock();
        const queue_empty = (self.pending.items.len == 0);
        self.mu.unlock();

        const per_slot_neural = self.eng.config.batched_spec and self.eng.hasActiveNeuralSpec() and
            (if (self.eng.spec) |*sp| sp.mode == .dflash2 and sp.num_draft_slots >= self.max_batch else false);

        if (B_dec == 1 and self.active_count == 1 and queue_empty and self.eng.hasActiveSpec()) {
            const sid = dec_slots[0];
            const neural_ok = !self.eng.hasActiveNeuralSpec() or per_slot_neural or (self.draft_owner_slot == sid);
            if (neural_ok) {
                self.stepSingleSlotSpeculative(sid) catch |err| {
                    self.completeSlot(sid, err);
                };
                return;
            }
        }

        // Batched continuous decode (with optional P7-L4 batched multi-user speculation!)
        if (B_dec > 1 and !per_slot_neural) self.draft_owner_slot = null;
        if (per_slot_neural) {
            self.stepBatchedSpecDecode(dec_slots[0..B_dec]);
        } else {
            self.stepBatchedDecode(dec_slots[0..B_dec]);
        }
    }

    /// Synchronizes `pld` with `slot_id`'s `verified_tokens` whenever `pld_owner_slot`
    /// does not match `slot_id` (e.g., transitioning out of concurrent batched decode
    /// or taking over solo decode from another slot). Prevents cross-request PLD history
    /// pollution and recovers matches from tokens generated during batched decode.
    pub fn syncPldOwner(
        pld_owner_slot: *?u32,
        pld: *spec_mod.PldMatcher,
        slot_id: u32,
        verified_tokens: []const u32,
    ) !void {
        if (pld_owner_slot.* != slot_id) {
            pld.reset();
            pld_owner_slot.* = null;
            try pld.appendTokens(verified_tokens);
            pld_owner_slot.* = slot_id;
        }
    }

    fn stepSingleSlotSpeculative(self: *EngineBatchScheduler, slot_id: u32) !void {
        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        const slot = &(self.active[slot_id] orelse return);
        const sp = &eng.spec.?;
        const per_slot_neural = eng.config.batched_spec and eng.hasActiveNeuralSpec() and sp.mode == .dflash2 and sp.num_draft_slots >= self.max_batch;
        const neural_active = eng.hasActiveNeuralSpec() and (per_slot_neural or self.draft_owner_slot == slot_id);

        if (sp.mode == .pld or sp.enable_pld) {
            try syncPldOwner(&self.pld_owner_slot, &sp.pld, slot_id, slot.verified_tokens.items);
        }

        const rem_gen: usize = @intCast(slot.job.req.max_tokens - slot.gen_count);
        const rem_ctx: usize = eng.kv.max_ctx - slot.kv_len;
        const max_k = @min(eng.config.draft_k, spec_mod.MAX_DRAFT_TOKENS);
        const k_want: usize = if (rem_gen > 1 and rem_ctx > 1 and max_k > 0)
            @min(max_k, @min(rem_gen - 1, rem_ctx - 1))
        else
            0;

        var prop = spec_mod.DraftProposal{};
        var tree_opt_val: ?spec_tree.DraftTree = null;
        const t_d0 = nowNs();
        if (k_want > 0) {
            if (sp.mode == .pld or sp.enable_pld) {
                const pld_k = if (sp.mode == .pld)
                    sp.pld.propose(slot.next_tok, prop.tokens[0..k_want], 3)
                else
                    sp.pld.proposeStrict68(slot.next_tok, prop.tokens[0..@min(k_want, 7)]);
                if (pld_k > 0) {
                    prop.count = pld_k;
                    prop.from_pld = true;
                    sp.stats.pld_cycles += 1;
                }
            }
            if (prop.count == 0 and neural_active) {
                const tree_cap: usize = if (eng.config.spec_tree_16) spec_tree.MAX_TREE_NODES else spec_tree.DEFAULT_TREE_NODES;
                if (eng.useTreeSpec(slot.sampling.temperature) and sp.mode == .dflash2 and k_want >= 2 and rem_ctx >= tree_cap) {
                    tree_opt_val = try eng.clusterDraftProposeTreeForSlot(slot_id, slot.next_tok, k_want, slot.sampling.temperature, true, &slot.rng);
                } else {
                    prop = try eng.clusterDraftProposeForSlot(slot_id, slot.next_tok, k_want, slot.sampling.temperature, &slot.rng);
                }
            }
        }
        const t_d1 = nowNs();
        sp.stats.draft_ns += t_d1 - t_d0;

        const step_pos = slot.kv_len;
        const tap_flag: u32 = if (neural_active) CtrlFlags.CAPTURE_TAPS else 0;
        const local_topks = eng.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        var peer_topks: [MAX_LOGITS_B]kernels_mod.LocalTopKOutput = undefined;

        if (tree_opt_val) |*tree| {
            const B = tree.count;
            var tctx = Engine.TreeVerifyContext{};
            for (0..B) |i| {
                tctx.tree_masks[i] = tree.ancestor_masks[i];
                tctx.pos_deltas[i] = @intCast(tree.pos_deltas[i]);
            }
            try eng.clusterForwardTreeVerifyForSlot(tree.tokens[0..B], step_pos, slot_id, &tctx, CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag, peer_topks[0..B]);
            sp.stats.verify_ns += nowNs() - t_d1;

            const peer_slice = if (eng.config.world_size == 2) peer_topks[0..B] else local_topks[0..B];
            const tvr = spec_tree.verifyTree(tree, local_topks[0..B], peer_slice, slot.sampling.temperature, slot.sampling.top_p, slot.sampling.top_k, &slot.rng);

            sp.stats.cycles += 1;
            sp.stats.proposed_tokens += B - 1;
            sp.stats.accepted_tokens += tvr.accepted_count;

            try slot.verified_tokens.append(self.allocator, tree.tokens[0]);

            var stopped = false;
            var emitted_acc: usize = 0;
            for (0..tvr.accepted_count) |k| {
                const acc_tok = tvr.accepted_tokens[k];
                slot.gen_count += 1;
                emitted_acc += 1;
                try slot.verified_tokens.append(self.allocator, acc_tok);
                if (!slot.job.pushToken(acc_tok)) {
                    slot.finish_reason = if (ct.isStopToken(acc_tok)) .stop else .aborted;
                    stopped = true;
                    break;
                }
                if (ct.isStopToken(acc_tok)) {
                    slot.finish_reason = .stop;
                    stopped = true;
                    break;
                }
                if (slot.gen_count >= slot.job.req.max_tokens) {
                    slot.finish_reason = .length;
                    stopped = true;
                    break;
                }
            }
            sp.stats.emitted_tokens += if (stopped) emitted_acc else (tvr.accepted_count + 1);

            const path_len = 1 + emitted_acc;
            var src_nodes: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
            var need_compact = false;
            for (0..emitted_acc) |k| {
                src_nodes[1 + k] = tvr.accepted_nodes[k];
                if (tvr.accepted_nodes[k] != 1 + k) need_compact = true;
            }
            if (need_compact) {
                try eng.clusterCompactKvTree(slot_id, step_pos, path_len, &src_nodes, neural_active);
            }

            slot.kv_len = step_pos + path_len;
            pm.slots[slot_id].kv_len = slot.kv_len;
            if (sp.mode == .pld or sp.enable_pld) {
                var path_toks: [spec_mod.MAX_VERIFY_B]u32 = undefined;
                path_toks[0] = tree.tokens[0];
                for (0..emitted_acc) |k| path_toks[1 + k] = tvr.accepted_tokens[k];
                try sp.pld.appendTokens(path_toks[0..path_len]);
            }
            if (neural_active) {
                const t_i0 = nowNs();
                try eng.clusterDraftIngestForSlot(slot_id, 0, path_len, step_pos);
                sp.stats.draft_ns += nowNs() - t_i0;
            }
            if (stopped) {
                self.completeSlot(slot_id, null);
                return;
            }

            const bonus = tvr.bonus_token;
            slot.next_tok = bonus;
            slot.gen_count += 1;
            if (!slot.job.pushToken(bonus)) {
                slot.finish_reason = if (ct.isStopToken(bonus)) .stop else .aborted;
                self.completeSlot(slot_id, null);
                return;
            }
            if (ct.isStopToken(bonus)) {
                slot.finish_reason = .stop;
                self.completeSlot(slot_id, null);
                return;
            }
            if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                slot.finish_reason = .length;
                self.completeSlot(slot_id, null);
                return;
            }
            return;
        }

        if (prop.count == 0) {
            const tok_arr = [1]u32{slot.next_tok};
            try eng.clusterForwardTokensForSlot(&tok_arr, step_pos, slot_id, CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag, 1, peer_topks[0..1]);
            sp.stats.verify_ns += nowNs() - t_d1;
            sp.stats.cycles += 1;
            sp.stats.emitted_tokens += 1;
            if (sp.mode == .pld or sp.enable_pld) try sp.pld.appendTokens(&tok_arr);
            if (neural_active) try eng.clusterDraftIngestForSlot(slot_id, 0, 1, step_pos);

            try slot.verified_tokens.append(self.allocator, slot.next_tok);
            slot.kv_len = step_pos + 1;
            pm.slots[slot_id].kv_len = slot.kv_len;

            const new_tok = mergeAndSampleToken(&local_topks[0], if (eng.config.world_size == 2) &peer_topks[0] else &local_topks[0], slot.sampling, &slot.rng);
            slot.next_tok = new_tok;
            slot.gen_count += 1;
            if (!slot.job.pushToken(new_tok)) {
                slot.finish_reason = if (ct.isStopToken(new_tok)) .stop else .aborted;
                self.completeSlot(slot_id, null);
                return;
            }
            if (ct.isStopToken(new_tok)) {
                slot.finish_reason = .stop;
                self.completeSlot(slot_id, null);
                return;
            }
            if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                slot.finish_reason = .length;
                self.completeSlot(slot_id, null);
                return;
            }
            return;
        }

        const B = 1 + prop.count;
        var verify_toks: [spec_mod.MAX_VERIFY_B]u32 = undefined;
        verify_toks[0] = slot.next_tok;
        @memcpy(verify_toks[1..B], prop.tokens[0..prop.count]);

        try eng.clusterForwardTokensForSlot(verify_toks[0..B], step_pos, slot_id, CtrlFlags.COMPUTE_LOGITS | CtrlFlags.SAMPLE_TOPK | tap_flag, B, peer_topks[0..B]);
        sp.stats.verify_ns += nowNs() - t_d1;

        const peer_slice = if (eng.config.world_size == 2) peer_topks[0..B] else local_topks[0..B];
        const vr = spec_mod.verifyBlock(&prop, local_topks[0..B], peer_slice, slot.sampling.temperature, slot.sampling.top_p, slot.sampling.top_k, &slot.rng);

        sp.stats.cycles += 1;
        sp.stats.proposed_tokens += prop.count;
        sp.stats.accepted_tokens += vr.accepted;

        // `verify_toks[0]` (the previous next_tok) is now committed in KV at `step_pos`.
        try slot.verified_tokens.append(self.allocator, verify_toks[0]);

        var stopped = false;
        var emitted_acc: usize = 0;
        for (0..vr.accepted) |k| {
            const acc_tok = prop.tokens[k];
            slot.gen_count += 1;
            emitted_acc += 1;
            try slot.verified_tokens.append(self.allocator, acc_tok);
            if (!slot.job.pushToken(acc_tok)) {
                slot.finish_reason = if (ct.isStopToken(acc_tok)) .stop else .aborted;
                stopped = true;
                break;
            }
            if (ct.isStopToken(acc_tok)) {
                slot.finish_reason = .stop;
                stopped = true;
                break;
            }
            if (slot.gen_count >= slot.job.req.max_tokens) {
                slot.finish_reason = .length;
                stopped = true;
                break;
            }
        }
        sp.stats.emitted_tokens += if (stopped) emitted_acc else (vr.accepted + 1);

        slot.kv_len = step_pos + 1 + emitted_acc;
        pm.slots[slot_id].kv_len = slot.kv_len;
        if (sp.mode == .pld or sp.enable_pld) {
            try sp.pld.appendTokens(verify_toks[0 .. 1 + emitted_acc]);
        }
        if (neural_active) {
            const t_i0 = nowNs();
            try eng.clusterDraftIngestForSlot(slot_id, 0, 1 + emitted_acc, step_pos);
            sp.stats.draft_ns += nowNs() - t_i0;
        }
        if (stopped) {
            self.completeSlot(slot_id, null);
            return;
        }

        // Emit bonus token (will be fed into KV on the next cycle)
        const bonus = vr.bonus_token;
        slot.next_tok = bonus;
        slot.gen_count += 1;
        if (!slot.job.pushToken(bonus)) {
            slot.finish_reason = if (ct.isStopToken(bonus)) .stop else .aborted;
            self.completeSlot(slot_id, null);
            return;
        }
        if (ct.isStopToken(bonus)) {
            slot.finish_reason = .stop;
            self.completeSlot(slot_id, null);
            return;
        }
        if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
            slot.finish_reason = .length;
            self.completeSlot(slot_id, null);
            return;
        }
    }

    /// Phase 7 Lever P7-L4: Batched Continuous Multi-User Speculation (c2..c4).
    /// Runs per-slot DFlash2 draft proposals (K=7 for c2, K=4 for c3, K=3 for c4, B_total <= 16),
    /// verifies ALL tokens across all active slots in ONE single batched target forward pass,
    /// and updates each slot's private DFlash2 SWA-2048 ring from its captured target taps!
    fn stepBatchedSpecDecode(self: *EngineBatchScheduler, dec_slots: []const u32) void {
        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        const sp = &eng.spec.?;
        self.pld_owner_slot = null;

        const use_batched_draft = eng.config.batched_draft and dec_slots.len >= 2 and sp.mode == .dflash2 and sp.fused_weights;
        const max_k_cfg = @min(eng.config.draft_k, spec_mod.MAX_DRAFT_TOKENS);
        const k_cap: usize = if (use_batched_draft) switch (dec_slots.len) {
            0 => return,
            1, 2 => @min(max_k_cfg, 7), // c2: 2 * 8 = 16
            3 => @min(max_k_cfg, @max(eng.config.batched_draft_k, 5)), // c3: 3 * 6 = 18
            else => @min(max_k_cfg, @min(eng.config.batched_draft_k, 7)), // c4: default K=4 -> 4 * 5 = 20!
        } else switch (dec_slots.len) {
            0 => return,
            1 => @min(max_k_cfg, 7),
            2 => @min(max_k_cfg, 7), // 2 * (1+7) = 16
            3 => @min(max_k_cfg, 4), // 3 * (1+4) = 15
            else => @min(max_k_cfg, 3), // 4 * (1+3) = 16
        };

        var ready_slots: [MAX_BATCH_SLOTS]u32 = undefined;
        var props: [MAX_BATCH_SLOTS]spec_mod.DraftProposal = undefined;
        var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var row_cnts: [MAX_BATCH_SLOTS]usize = undefined;
        var step_positions: [MAX_BATCH_SLOTS]usize = undefined;
        var anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var ready_n: usize = 0;

        var flat_toks: [MAX_DECODE_B]u32 = undefined;
        var flat_slots: [MAX_DECODE_B]u32 = undefined;
        var flat_pos: [MAX_DECODE_B]u32 = undefined;
        var B_total: usize = 0;

        const t_d0 = nowNs();
        if (use_batched_draft) {
            // Prepare all slots and collect those eligible for K>0 batched DFlash2 drafting
            var b_sids: [MAX_BATCH_SLOTS]u32 = undefined;
            var b_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
            var b_temps: [MAX_BATCH_SLOTS]f32 = undefined;
            var b_rngs: [MAX_BATCH_SLOTS]*SplitMix64 = undefined;
            var b_k_wants: [MAX_BATCH_SLOTS]usize = undefined;
            var b_ready_idx: [MAX_BATCH_SLOTS]usize = undefined;
            var b_n: usize = 0;
            var b_max_k: usize = 0;

            for (dec_slots) |sid| {
                const slot = &(self.active[sid] orelse continue);
                const rem_gen: usize = @intCast(slot.job.req.max_tokens - slot.gen_count);
                const rem_ctx: usize = eng.kv.max_ctx - slot.kv_len;
                const k_want: usize = if (rem_gen > 1 and rem_ctx > 1 and k_cap > 0)
                    @min(k_cap, @min(rem_gen - 1, rem_ctx - 1))
                else
                    0;

                eng.ensurePagedSlotCapacity(sid, slot.kv_len + 1 + k_want) catch |err| {
                    self.completeSlot(sid, err);
                    continue;
                };

                ready_slots[ready_n] = sid;
                props[ready_n] = .{};
                step_positions[ready_n] = slot.kv_len;
                anchors[ready_n] = slot.next_tok;
                if (k_want > 0) {
                    b_sids[b_n] = sid;
                    b_anchors[b_n] = slot.next_tok;
                    b_temps[b_n] = slot.sampling.temperature;
                    b_rngs[b_n] = &slot.rng;
                    b_k_wants[b_n] = k_want;
                    b_ready_idx[b_n] = ready_n;
                    if (k_want > b_max_k) b_max_k = k_want;
                    b_n += 1;
                }
                ready_n += 1;
            }

            if (b_n >= 2 and b_max_k > 0) {
                var b_props: [MAX_BATCH_SLOTS]spec_mod.DraftProposal = undefined;
                eng.clusterDraftProposeBatched(
                    b_sids[0..b_n],
                    b_anchors[0..b_n],
                    b_max_k,
                    b_temps[0..b_n],
                    b_rngs[0..b_n],
                    b_props[0..b_n],
                ) catch |err| {
                    for (ready_slots[0..ready_n]) |sid| self.completeSlot(sid, err);
                    return;
                };
                for (0..b_n) |bi| {
                    var p = b_props[bi];
                    if (p.count > b_k_wants[bi]) p.count = b_k_wants[bi];
                    props[b_ready_idx[bi]] = p;
                }
            } else if (b_n == 1) {
                const ri = b_ready_idx[0];
                props[ri] = eng.clusterDraftProposeForSlot(b_sids[0], b_anchors[0], b_k_wants[0], b_temps[0], b_rngs[0]) catch |err| {
                    self.completeSlot(b_sids[0], err);
                    return;
                };
            }

            for (0..ready_n) |i| {
                const sid = ready_slots[i];
                const prop = &props[i];
                const cnt = 1 + prop.count;
                tiger.assertAlways(B_total + cnt <= MAX_DECODE_B, "batched spec B_total <= MAX_DECODE_B");
                row_offs[i] = B_total;
                row_cnts[i] = cnt;
                flat_toks[B_total] = anchors[i];
                flat_slots[B_total] = sid;
                flat_pos[B_total] = @intCast(step_positions[i]);
                for (0..prop.count) |k| {
                    flat_toks[B_total + 1 + k] = prop.tokens[k];
                    flat_slots[B_total + 1 + k] = sid;
                    flat_pos[B_total + 1 + k] = @intCast(step_positions[i] + 1 + k);
                }
                B_total += cnt;
            }
        } else {
            for (dec_slots) |sid| {
                const slot = &(self.active[sid] orelse continue);
                const rem_gen: usize = @intCast(slot.job.req.max_tokens - slot.gen_count);
                const rem_ctx: usize = eng.kv.max_ctx - slot.kv_len;
                const k_want: usize = if (rem_gen > 1 and rem_ctx > 1 and k_cap > 0)
                    @min(k_cap, @min(rem_gen - 1, rem_ctx - 1))
                else
                    0;

                eng.ensurePagedSlotCapacity(sid, slot.kv_len + 1 + k_want) catch |err| {
                    self.completeSlot(sid, err);
                    continue;
                };

                var prop = spec_mod.DraftProposal{};
                if (k_want > 0) {
                    prop = eng.clusterDraftProposeForSlot(sid, slot.next_tok, k_want, slot.sampling.temperature, &slot.rng) catch |err| {
                        self.completeSlot(sid, err);
                        continue;
                    };
                }
                const cnt = 1 + prop.count;
                tiger.assertAlways(B_total + cnt <= MAX_DECODE_B, "batched spec B_total <= MAX_DECODE_B");

                ready_slots[ready_n] = sid;
                props[ready_n] = prop;
                row_offs[ready_n] = B_total;
                row_cnts[ready_n] = cnt;
                step_positions[ready_n] = slot.kv_len;
                anchors[ready_n] = slot.next_tok;
                ready_n += 1;

                flat_toks[B_total] = slot.next_tok;
                flat_slots[B_total] = sid;
                flat_pos[B_total] = @intCast(slot.kv_len);
                for (0..prop.count) |k| {
                    flat_toks[B_total + 1 + k] = prop.tokens[k];
                    flat_slots[B_total + 1 + k] = sid;
                    flat_pos[B_total + 1 + k] = @intCast(slot.kv_len + 1 + k);
                }
                B_total += cnt;
            }
        }
        const t_d1 = nowNs();
        sp.stats.draft_ns += t_d1 - t_d0;
        if (ready_n == 0) return;

        var peer_topks: [MAX_DECODE_B]kernels_mod.LocalTopKOutput = undefined;
        eng.clusterForwardBatchedDecodeEx(
            flat_toks[0..B_total],
            flat_slots[0..B_total],
            flat_pos[0..B_total],
            true,
            peer_topks[0..B_total],
        ) catch |err| {
            for (ready_slots[0..ready_n]) |sid| self.completeSlot(sid, err);
            return;
        };
        sp.stats.verify_ns += nowNs() - t_d1;

        const local_topks = eng.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        var ing_src_rows: [spec_mod.MAX_DRAFT_BATCH]u32 = undefined;
        var ing_slots: [spec_mod.MAX_DRAFT_BATCH]u32 = undefined;
        var ing_pos: [spec_mod.MAX_DRAFT_BATCH]u32 = undefined;
        var ing_n: usize = 0;
        var defer_complete: [MAX_BATCH_SLOTS]bool = @splat(false);

        for (0..ready_n) |i| {
            const sid = ready_slots[i];
            const slot = &(self.active[sid] orelse continue);
            const off = row_offs[i];
            const cnt = row_cnts[i];
            const step_pos = step_positions[i];
            const prop = &props[i];
            const l_slice = local_topks[off .. off + cnt];
            const p_slice = if (eng.config.world_size == 2) peer_topks[off .. off + cnt] else l_slice;

            slot.verified_tokens.append(self.allocator, anchors[i]) catch |err| {
                self.completeSlot(sid, err);
                continue;
            };

            if (prop.count == 0) {
                sp.stats.cycles += 1;
                sp.stats.emitted_tokens += 1;
                slot.kv_len = step_pos + 1;
                pm.slots[sid].kv_len = slot.kv_len;
                if (use_batched_draft) {
                    ing_src_rows[ing_n] = @intCast(off);
                    ing_slots[ing_n] = sid;
                    ing_pos[ing_n] = @intCast(step_pos);
                    ing_n += 1;
                } else {
                    eng.clusterDraftIngestForSlot(sid, off, 1, step_pos) catch |err| {
                        self.completeSlot(sid, err);
                        continue;
                    };
                }
                const sampled = mergeAndSampleToken(&l_slice[0], &p_slice[0], slot.sampling, &slot.rng);
                slot.next_tok = sampled;
                slot.gen_count += 1;
                if (!slot.job.pushToken(sampled)) {
                    slot.finish_reason = if (ct.isStopToken(sampled)) .stop else .aborted;
                    if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                    continue;
                }
                if (ct.isStopToken(sampled)) {
                    slot.finish_reason = .stop;
                    if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                    continue;
                }
                if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                    slot.finish_reason = .length;
                    if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                    continue;
                }
                continue;
            }

            const vr = spec_mod.verifyBlock(prop, l_slice, p_slice, slot.sampling.temperature, slot.sampling.top_p, slot.sampling.top_k, &slot.rng);
            sp.stats.cycles += 1;
            sp.stats.proposed_tokens += prop.count;
            sp.stats.accepted_tokens += vr.accepted;

            var stopped = false;
            var emitted_acc: usize = 0;
            for (0..vr.accepted) |k| {
                const acc_tok = prop.tokens[k];
                slot.gen_count += 1;
                emitted_acc += 1;
                slot.verified_tokens.append(self.allocator, acc_tok) catch |err| {
                    self.completeSlot(sid, err);
                    stopped = true;
                    break;
                };
                if (!slot.job.pushToken(acc_tok)) {
                    slot.finish_reason = if (ct.isStopToken(acc_tok)) .stop else .aborted;
                    stopped = true;
                    break;
                }
                if (ct.isStopToken(acc_tok)) {
                    slot.finish_reason = .stop;
                    stopped = true;
                    break;
                }
                if (slot.gen_count >= slot.job.req.max_tokens) {
                    slot.finish_reason = .length;
                    stopped = true;
                    break;
                }
            }
            if (self.active[sid] == null) continue;
            sp.stats.emitted_tokens += if (stopped) emitted_acc else (vr.accepted + 1);

            slot.kv_len = step_pos + 1 + emitted_acc;
            pm.slots[sid].kv_len = slot.kv_len;
            if (use_batched_draft) {
                for (0..(1 + emitted_acc)) |ri| {
                    ing_src_rows[ing_n] = @intCast(off + ri);
                    ing_slots[ing_n] = sid;
                    ing_pos[ing_n] = @intCast(step_pos + ri);
                    ing_n += 1;
                }
            } else {
                const t_i0 = nowNs();
                eng.clusterDraftIngestForSlot(sid, off, 1 + emitted_acc, step_pos) catch |err| {
                    self.completeSlot(sid, err);
                    continue;
                };
                sp.stats.draft_ns += nowNs() - t_i0;
            }

            if (stopped) {
                if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                continue;
            }

            const bonus = vr.bonus_token;
            slot.next_tok = bonus;
            slot.gen_count += 1;
            if (!slot.job.pushToken(bonus)) {
                slot.finish_reason = if (ct.isStopToken(bonus)) .stop else .aborted;
                if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                continue;
            }
            if (ct.isStopToken(bonus)) {
                slot.finish_reason = .stop;
                if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                continue;
            }
            if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                slot.finish_reason = .length;
                if (use_batched_draft) defer_complete[i] = true else self.completeSlot(sid, null);
                continue;
            }
        }
        if (use_batched_draft and ing_n > 0) {
            const t_i0 = nowNs();
            eng.clusterDraftIngestBatched(ing_src_rows[0..ing_n], ing_slots[0..ing_n], ing_pos[0..ing_n]) catch |err| {
                for (ready_slots[0..ready_n]) |sid| {
                    if (self.active[sid] != null) self.completeSlot(sid, err);
                }
                return;
            };
            sp.stats.draft_ns += nowNs() - t_i0;
        }
        if (use_batched_draft) {
            for (0..ready_n) |i| {
                if (defer_complete[i] and self.active[ready_slots[i]] != null) {
                    self.completeSlot(ready_slots[i], null);
                }
            }
        }
    }

    fn stepBatchedDecode(self: *EngineBatchScheduler, dec_slots: []const u32) void {
        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        self.pld_owner_slot = null;

        // Pre-allocate page capacity per slot individually so a single-slot OutOfPages
        // error only completes that slot and frees its pins instead of killing healthy siblings!
        var ready_slots: [MAX_BATCH_SLOTS]u32 = undefined;
        var toks: [MAX_BATCH_SLOTS]u32 = undefined;
        var pos_arr: [MAX_BATCH_SLOTS]u32 = undefined;
        var ready_n: usize = 0;
        for (dec_slots) |sid| {
            const slot = &(self.active[sid] orelse continue);
            eng.ensurePagedSlotCapacity(sid, slot.kv_len + 1) catch |err| {
                self.completeSlot(sid, err);
                continue;
            };
            ready_slots[ready_n] = sid;
            toks[ready_n] = slot.next_tok;
            pos_arr[ready_n] = @intCast(slot.kv_len);
            ready_n += 1;
        }
        if (ready_n == 0) return;

        var peer_topks: [MAX_BATCH_SLOTS]kernels_mod.LocalTopKOutput = undefined;
        eng.clusterForwardBatchedDecode(toks[0..ready_n], ready_slots[0..ready_n], pos_arr[0..ready_n], peer_topks[0..ready_n]) catch |err| {
            for (ready_slots[0..ready_n]) |sid| self.completeSlot(sid, err);
            return;
        };

        const local_topks = eng.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        for (ready_slots[0..ready_n], 0..) |sid, i| {
            const slot = &(self.active[sid] orelse continue);
            slot.verified_tokens.append(self.allocator, toks[i]) catch |err| {
                self.completeSlot(sid, err);
                continue;
            };
            slot.kv_len += 1;
            pm.slots[sid].kv_len = slot.kv_len;

            const sampled = mergeAndSampleToken(
                &local_topks[i],
                if (eng.config.world_size == 2) &peer_topks[i] else &local_topks[i],
                slot.sampling,
                &slot.rng,
            );
            slot.next_tok = sampled;
            slot.gen_count += 1;

            if (!slot.job.pushToken(sampled)) {
                slot.finish_reason = if (ct.isStopToken(sampled)) .stop else .aborted;
                self.completeSlot(sid, null);
                continue;
            }
            if (ct.isStopToken(sampled)) {
                slot.finish_reason = .stop;
                self.completeSlot(sid, null);
                continue;
            }
            if (slot.gen_count >= slot.job.req.max_tokens or slot.kv_len >= eng.kv.max_ctx) {
                slot.finish_reason = .length;
                self.completeSlot(sid, null);
                continue;
            }
        }
    }

    fn completeSlot(self: *EngineBatchScheduler, slot_id: u32, err_opt: ?anyerror) void {
        var slot = self.active[slot_id] orelse return;
        self.active[slot_id] = null;
        self.active_count -= 1;
        if (self.pld_owner_slot == slot_id) {
            self.pld_owner_slot = null;
        }

        const eng = self.eng;
        const pm = &eng.paged_mgr.?;
        const t_end = nowNs();

        if (err_opt == null and slot.verified_tokens.items.len > 0) {
            const vlen = @min(slot.verified_tokens.items.len, slot.kv_len);
            const pt_row = eng.pageTableRow(slot_id);
            const ok_commit = blk: {
                _ = pm.commitBlocks(slot_id, slot.verified_tokens.items[0..vlen], slot.media_digests, pt_row) catch break :blk false;
                eng.saveDraftPagesForSlot(slot_id, vlen) catch {};
                pm.finishSlot(slot_id, slot.verified_tokens.items[0..vlen], slot.media_digests, slot.kv_len, pt_row) catch break :blk false;
                break :blk true;
            };
            if (!ok_commit) {
                pm.invalidateSlot(slot_id);
                if (eng.spec) |*sp| sp.resetSlotKv(slot_id);
                if (self.draft_owner_slot == slot_id) {
                    self.draft_owner_slot = null;
                }
            }
        } else {
            pm.invalidateSlot(slot_id);
            if (eng.spec) |*sp| sp.resetSlotKv(slot_id);
            if (self.draft_owner_slot == slot_id) {
                self.draft_owner_slot = null;
            }
        }

        const prompt_ms = if (slot.t_prefill_end >= slot.t_prefill_start)
            @as(f64, @floatFromInt(slot.t_prefill_end - slot.t_prefill_start)) / 1e6
        else
            @as(f64, @floatFromInt(t_end - slot.t_prefill_start)) / 1e6;
        const pred_ms = if (slot.t_decode_start > 0 and t_end >= slot.t_decode_start)
            @as(f64, @floatFromInt(t_end - slot.t_decode_start)) / 1e6
        else
            0.0;

        const res = srv.GenerateResult{
            .prompt_tokens = @intCast(slot.prompt_tokens.len),
            .completion_tokens = slot.gen_count,
            .cached_tokens = @intCast(slot.prefix_hit),
            .prompt_ms = prompt_ms,
            .predicted_ms = pred_ms,
            .finish_reason = slot.finish_reason,
        };
        const job = slot.job;
        slot.deinitResources(&eng.ctx, self.allocator);
        job.finish(res, err_opt);
    }
};

// ============================================================================
// Unit Tests (Pure CPU — Distributed Top-K Merge, Sampling, Placeholder Expansion)
// ============================================================================

test "mergeAndSampleToken greedy exact tie-break and sampling" {
    var local = kernels_mod.LocalTopKOutput{
        .max_logit = 10.0,
        .sum_exp = 2.0,
        .count = 3,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
    local.entries[0] = .{ .logit = 10.0, .token_id = 42 };
    local.entries[1] = .{ .logit = 8.0, .token_id = 100 };
    local.entries[2] = .{ .logit = 7.5, .token_id = 5 };

    var peer = kernels_mod.LocalTopKOutput{
        .max_logit = 10.5,
        .sum_exp = 2.5,
        .count = 2,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
    peer.entries[0] = .{ .logit = 10.5, .token_id = 150000 };
    peer.entries[1] = .{ .logit = 10.0, .token_id = 101024 };

    var rng = SplitMix64.init(123);
    try std.testing.expectEqual(@as(u32, 150000), mergeAndSampleToken(&local, &peer, .{ .temperature = 0.0 }, &rng));

    // Exact tie -> lower token_id wins
    peer.entries[0].logit = 10.0;
    try std.testing.expectEqual(@as(u32, 42), mergeAndSampleToken(&local, &peer, .{ .temperature = 0.0 }, &rng));

    // Stochastic sampling returns a valid candidate
    const sampled = mergeAndSampleToken(&local, &peer, .{ .temperature = 0.8, .top_p = 0.9, .top_k = 4, .seed = 7 }, &rng);
    try std.testing.expect(sampled == 42 or sampled == 150000 or sampled == 101024 or sampled == 100);
}

test "expandPlaceholder replaces markers in exact order" {
    const reps = [_][]const u8{ "<|image_start|><|patch|><|patch|><|image_end|>", "<|image_start|><|patch|><|image_end|>" };
    const out = try expandPlaceholder(std.testing.allocator, "A <|patch|> and B <|patch|>!", "<|patch|>", &reps);
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualStrings(
        "A <|image_start|><|patch|><|patch|><|image_end|> and B <|image_start|><|patch|><|image_end|>!",
        out,
    );
}

test "P6-L9 PagedKvManager: multi-turn hit, cross-slot SWA copy, SWA slack safety & multimodal SHA-256 anti-collision" {
    const alloc = std.testing.allocator;
    // Pool of 16 physical 64-tok pages, 4 slots, max 16 pages/seq, swa_capacity = 2048 + 256 (slack = 256)
    var pm = try PagedKvManager.init(alloc, 16, 4, 16, constants.SLIDING_WINDOW + 256);
    defer pm.deinit();

    var pt: [4][16]u32 = @splat(@splat(0));

    // 1. Cold Turn 1 on slot 0 (200 tokens = 3 full pages + 8-tok tail)
    var turn1: [200]u32 = undefined;
    for (&turn1, 0..) |*t, i| t.* = @intCast(1000 + i);
    const p1 = try pm.prepareSlot(0, &turn1, &.{}, &pt[0], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), p1.prefix_hit);
    try std.testing.expect(p1.swa_copy_from == null);
    _ = try pm.ensurePages(0, turn1.len, &pt[0]);
    try std.testing.expectEqual(@as(usize, 4), pm.slots[0].pages.items.len);
    // Simulate speculative overshoot allocating page 4, then rewinding kv_len to 200 on finish!
    _ = try pm.ensurePages(0, 260, &pt[0]);
    try std.testing.expectEqual(@as(usize, 5), pm.slots[0].pages.items.len);
    try pm.finishSlot(0, &turn1, &.{}, turn1.len, &pt[0]);
    pm.radix.verifyInvariants();
    // 3 full blocks cached, 2 unindexed tail/spec pages freed cleanly -> pinned_pages == 0!
    const st1 = pm.radix.stats();
    try std.testing.expectEqual(@as(u32, 3), st1.cached_pages);
    try std.testing.expectEqual(@as(u32, 0), st1.pinned_pages);

    // 2. Warm Turn 2 on slot 0 extending turn1 (260 tokens): hits 192 tokens with ZERO SWA copy!
    var turn2: [260]u32 = undefined;
    @memcpy(turn2[0..200], &turn1);
    for (turn2[200..], 200..) |*t, i| t.* = @intCast(2000 + i);
    const p2 = try pm.prepareSlot(0, &turn2, &.{}, &pt[0], false, false, null);
    try std.testing.expectEqual(@as(usize, 192), p2.prefix_hit);
    try std.testing.expect(p2.swa_copy_from == null);

    // 3. Cross-slot concurrent user on slot 1 sharing the exact same 200-tok prefix:
    // Hits 192 tokens AND signals swa_copy_from = 0!
    const p_cross = try pm.prepareSlot(1, &turn2, &.{}, &pt[1], false, false, null);
    try std.testing.expectEqual(@as(usize, 192), p_cross.prefix_hit);
    try std.testing.expectEqual(@as(?u32, 0), p_cross.swa_copy_from);
    try std.testing.expectEqualSlices(u32, pt[0][0..3], pt[1][0..3]); // Zero-copy shared physical pages!

    // Finish both slots cleanly
    _ = try pm.ensurePages(0, turn2.len, &pt[0]);
    try pm.finishSlot(0, &turn2, &.{}, turn2.len, &pt[0]);
    _ = try pm.ensurePages(1, turn2.len, &pt[1]);
    try pm.finishSlot(1, &turn2, &.{}, turn2.len, &pt[1]);
    pm.radix.verifyInvariants();
    try std.testing.expectEqual(@as(u32, 0), pm.radix.stats().pinned_pages);

    // 4. SWA ring slack safety (turn2 cached 4 full blocks = 256 tokens; swa_slack = 256):
    // At exact boundary kv_len = 256 + 256 = 512, SWA is still intact -> hits 256!
    pm.slots[0].kv_len = 256 + 256;
    pm.slots[1].kv_len = 256 + 256;
    const p_edge = try pm.prepareSlot(2, &turn2, &.{}, &pt[2], false, false, null);
    try std.testing.expectEqual(@as(usize, 256), p_edge.prefix_hit);
    pm.invalidateSlot(2); // Abort slot 2 probe (never copied to GPU)
    // 1 token past boundary (kv_len = 256 + 257 = 513 > 256 + swa_slack), SWA ring overwrote window -> MUST refuse!
    pm.slots[0].kv_len = 256 + 257;
    pm.slots[1].kv_len = 256 + 257;
    const p_stale = try pm.prepareSlot(2, &turn2, &.{}, &pt[2], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), p_stale.prefix_hit);

    // 5. Multimodal SHA-256 prefix caching & anti-collision!
    // Tokens [0..64): pure text; [64..128): image placeholder span; [128..160): user question
    var mm_toks: [160]u32 = undefined;
    for (0..64) |i| mm_toks[i] = @intCast(500 + i);
    for (64..128) |i| mm_toks[i] = constants.IMAGE_TOKEN_ID;
    for (128..160) |i| mm_toks[i] = @intCast(700 + i);

    const url_a = try alloc.dupe(u8, "data:image/png;base64,AAAA_CAT_IMAGE");
    defer alloc.free(url_a);
    const url_b = try alloc.dupe(u8, "data:image/png;base64,BBBB_DOG_IMAGE");
    defer alloc.free(url_b);
    const att_a = [_]ct.MediaAttachment{.{ .kind = .image, .url = url_a }};
    const att_b = [_]ct.MediaAttachment{.{ .kind = .image, .url = url_b }};
    const img_cnts = [_]usize{64};

    const dig_a = try computeAttachmentDigests(alloc, &mm_toks, &att_a, &img_cnts, &.{}, &.{});
    defer alloc.free(dig_a);
    const dig_b = try computeAttachmentDigests(alloc, &mm_toks, &att_b, &img_cnts, &.{}, &.{});
    defer alloc.free(dig_b);

    // Store image A on slot 3
    const pm_a1 = try pm.prepareSlot(3, &mm_toks, dig_a, &pt[3], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), pm_a1.prefix_hit);
    _ = try pm.ensurePages(3, mm_toks.len, &pt[3]);
    try pm.finishSlot(3, &mm_toks, dig_a, mm_toks.len, &pt[3]);
    pm.radix.verifyInvariants();

    // Repeat with SAME image A -> hits ALL 128 tokens (block 0 text + block 1 image)!
    const pm_a2 = try pm.prepareSlot(3, &mm_toks, dig_a, &pt[3], false, false, null);
    try std.testing.expectEqual(@as(usize, 128), pm_a2.prefix_hit);
    pm.releaseSlotPins(3);

    // Repeat with DIFFERENT image B (identical placeholder tokens!) -> hits ONLY block 0 (64 text tokens),
    // NEVER collides on block 1 (image block)!
    const pm_b = try pm.prepareSlot(3, &mm_toks, dig_b, &pt[3], false, false, null);
    try std.testing.expectEqual(@as(usize, 64), pm_b.prefix_hit);
    pm.releaseSlotPins(3);
    pm.radix.verifyInvariants();
    try std.testing.expectEqual(@as(u32, 0), pm.radix.stats().pinned_pages);
}

test "P6-L9/P6-L10a adversarial: overwrite isolation, ring-wrap watermark, multi-session LRU & neural-spec tap cap" {
    const alloc = std.testing.allocator;
    const swa_cap = constants.SLIDING_WINDOW + 256; // 2304 (slack = 256)
    var pm = try PagedKvManager.init(alloc, 128, 4, 64, swa_cap);
    defer pm.deinit();

    var pt: [4][64]u32 = @splat(@splat(0));

    // --- 1. Bug 2A: Active-slot cold overwrite MUST clear old SWA metadata immediately ---
    var prompt_a: [200]u32 = undefined;
    var prompt_b: [200]u32 = undefined;
    for (&prompt_a, 0..) |*t, i| t.* = @intCast(1000 + i);
    for (&prompt_b, 0..) |*t, i| t.* = @intCast(9000 + i);

    _ = try pm.prepareSlot(0, &prompt_a, &.{}, &pt[0], false, false, null);
    _ = try pm.ensurePages(0, prompt_a.len, &pt[0]);
    try pm.finishSlot(0, &prompt_a, &.{}, prompt_a.len, &pt[0]);

    // Slot 0 cold-starts prompt_b (miss) -> MUST wipe slot 0's prompt_a SWA metadata immediately!
    const p_b = try pm.prepareSlot(0, &prompt_b, &.{}, &pt[0], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), p_b.prefix_hit);
    pm.slots[0].in_use = true;

    // Concurrent slot 1 arriving with prompt_a while slot 0 is overwriting its SWA ring MUST NOT copy slot 0!
    const p_a_race = try pm.prepareSlot(1, &prompt_a, &.{}, &pt[1], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), p_a_race.prefix_hit);
    pm.invalidateSlot(0);
    pm.invalidateSlot(1);

    // --- 2. Bug 2B: Monotonic swa_valid_start catches ring-wrap-then-shorter-branch & spec overshoot ---
    var long_prompt: [2600]u32 = undefined;
    for (&long_prompt, 0..) |*t, i| t.* = @intCast(50000 + i);

    _ = try pm.prepareSlot(0, &long_prompt, &.{}, &pt[0], false, false, null);
    _ = try pm.ensurePages(0, long_prompt.len, &pt[0]);
    pm.recordSlotWriteEnd(0, long_prompt.len); // wrote up to 2600 -> swa_valid_start = 2600 - 2304 = 296
    try pm.finishSlot(0, &long_prompt, &.{}, long_prompt.len, &pt[0]);
    try std.testing.expectEqual(@as(usize, 296), pm.slots[0].swa_valid_start);

    // Rewind to 2368 (win_start = 2368 - 2048 = 320 >= 296) -> VALID hit!
    var mid_branch: [2400]u32 = undefined;
    @memcpy(&mid_branch, long_prompt[0..2400]);
    mid_branch[2399] = 777777;
    const p_mid = try pm.prepareSlot(0, &mid_branch, &.{}, &pt[0], false, false, null);
    try std.testing.expectEqual(@as(usize, 2368), p_mid.prefix_hit);
    try std.testing.expectEqual(@as(usize, 296), pm.slots[0].swa_valid_start); // Watermark preserved!
    _ = try pm.ensurePages(0, mid_branch.len, &pt[0]);
    pm.recordSlotWriteEnd(0, mid_branch.len);
    try pm.finishSlot(0, &mid_branch, &.{}, mid_branch.len, &pt[0]);
    // Now kv_len = 2400, swa_valid_start = 296.

    // Shorter branch at 2176: kv_len - 2176 = 224 <= slack (256), naive check would FALSELY PASS!
    // Needed window starts at 2176 - 2048 = 128 < swa_valid_start (296) -> MUST REFUSE!
    var short_branch: [2200]u32 = undefined;
    @memcpy(&short_branch, long_prompt[0..2200]);
    short_branch[2199] = 888888;
    const p_short = try pm.prepareSlot(1, &short_branch, &.{}, &pt[1], false, false, null);
    try std.testing.expectEqual(@as(usize, 0), p_short.prefix_hit);
    pm.invalidateSlot(1);

    // --- 3. Bug 12: Neural spec non-owner slot MUST cap prefix_hit to draft_tail_start ---
    // Prompt of length 3000 (draft_tail_start = 3000 - 2048 = 952 -> max_cold_draft_blocks = 14 -> 896 toks)
    // Setup intact slot 0 with 3000-tok prefix (`swa_valid_start = 3000 - 2304 = 696`, wait: at 896, win_start = 0 < 696!).
    // Test short 1000-tok prompt on intact slot 0 (`swa_valid_start = 0`) with neural_spec=true, draft_owner_match=false:
    pm.resetAll();
    var p1000: [1000]u32 = undefined;
    for (&p1000, 0..) |*t, i| t.* = @intCast(3000 + i);
    _ = try pm.prepareSlot(0, &p1000, &.{}, &pt[0], false, false, null);
    _ = try pm.ensurePages(0, p1000.len, &pt[0]);
    pm.recordSlotWriteEnd(0, p1000.len);
    try pm.finishSlot(0, &p1000, &.{}, p1000.len, &pt[0]);

    // Non-owner slot (`draft_owner_match = false`) with `neural_spec_active = true` on 1000-tok prompt
    // (`draft_tail_start = 0`) MUST return `prefix_hit = 0, draft_reused = false` so full taps [0..1000) are captured!
    const p_non_owner = try pm.prepareSlot(0, &p1000, &.{}, &pt[0], true, false, null);
    try std.testing.expectEqual(@as(usize, 0), p_non_owner.prefix_hit);
    try std.testing.expect(!p_non_owner.draft_reused);

    // --- 4. Bug 4: Multi-session 4-slot LRU selectBestFreeSlot ---
    pm.resetAll();
    var sess: [5][140]u32 = undefined;
    for (0..5) |k| {
        for (0..140) |i| sess[k][i] = @intCast((k + 1) * 10000 + i);
    }
    // Sessions 0..3 populate slots 0..3 cleanly
    var slot_of: [4]u32 = undefined;
    for (0..4) |k| {
        const s = pm.selectBestFreeSlot(&sess[k], &.{}, 4, null).?;
        slot_of[k] = s;
        const pr = try pm.prepareSlot(s, &sess[k], &.{}, &pt[s], false, false, null);
        try std.testing.expectEqual(@as(usize, 0), pr.prefix_hit);
        _ = try pm.ensurePages(s, sess[k].len, &pt[s]);
        try pm.finishSlot(s, &sess[k], &.{}, sess[k].len, &pt[s]);
    }
    // Returning to Session 0 MUST re-select `slot_of[0]` with 128-tok hit & ZERO SWA copy!
    const s0_again = pm.selectBestFreeSlot(&sess[0], &.{}, 4, null).?;
    try std.testing.expectEqual(slot_of[0], s0_again);
    const pr0_again = try pm.prepareSlot(s0_again, &sess[0], &.{}, &pt[s0_again], false, false, null);
    try std.testing.expectEqual(@as(usize, 128), pr0_again.prefix_hit);
    try std.testing.expect(pr0_again.swa_copy_from == null);
    try pm.finishSlot(s0_again, &sess[0], &.{}, sess[0].len, &pt[s0_again]);

    // Cold Session 4 MUST evict LRU slot (`slot_of[1]`, since `slot_of[0]` was just touched)!
    const s4 = pm.selectBestFreeSlot(&sess[4], &.{}, 4, null).?;
    try std.testing.expectEqual(slot_of[1], s4);

    // --- 5. Bug 3: Per-slot OutOfPages isolation frees victim's pins while keeping sibling intact ---
    var tight_pm = try PagedKvManager.init(alloc, 4, 2, 8, swa_cap);
    defer tight_pm.deinit();
    var pt_t: [2][8]u32 = @splat(@splat(0));
    _ = try tight_pm.ensurePages(0, 128, &pt_t[0]); // 2 pages
    _ = try tight_pm.ensurePages(1, 128, &pt_t[1]); // 2 pages -> pool full (4/4 pinned)
    try std.testing.expectError(error.OutOfPages, tight_pm.ensurePages(1, 192, &pt_t[1]));
    // Only slot 1 fails & invalidates -> frees its 2 pages; sibling slot 0 continues cleanly!
    tight_pm.invalidateSlot(1);
    _ = try tight_pm.ensurePages(0, 192, &pt_t[0]); // succeeds using freed page!
    try std.testing.expectEqual(@as(u32, 3), tight_pm.radix.stats().pinned_pages);
    tight_pm.invalidateSlot(0);
    try std.testing.expectEqual(@as(u32, 0), tight_pm.radix.stats().pinned_pages);
}

test "P6-L10a BatchJob ring backpressure, early client abort & error propagation" {
    const dummy_req = srv.GenerateRequest{
        .model = "muse-spark",
        .prompt = "hi",
        .prompt_tokens = &.{ 1, 2, 3 },
        .attachments = &.{},
        .max_tokens = 256,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .seed = 42,
        .stop = &.{},
        .reasoning_effort = .low,
        .stream = true,
        .response_format = null,
        .tools = null,
    };

    // 1. Backpressure test: push 200 tokens (> 3x RING_CAP=64) across producer/consumer threads
    {
        var received: [200]u32 = undefined;
        var recv_count: usize = 0;
        const Sink = struct {
            buf: *[200]u32,
            cnt: *usize,
            fn cb(ctx_ptr: ?*anyopaque, tok: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
                s.buf[s.cnt.*] = tok;
                s.cnt.* += 1;
                return true;
            }
        };
        var sink = Sink{ .buf = &received, .cnt = &recv_count };
        var job = BatchJob{
            .req = &dummy_req,
            .on_token_ctx = &sink,
            .on_token = Sink.cb,
        };

        const prod = try std.Thread.spawn(.{}, struct {
            fn run(j: *BatchJob) void {
                for (0..200) |i| {
                    if (!j.pushToken(@intCast(1000 + i))) break;
                }
                j.finish(.{ .prompt_tokens = 3, .completion_tokens = 200, .finish_reason = .stop }, null);
            }
        }.run, .{&job});

        const res = try job.drainUntilDone();
        prod.join();
        try std.testing.expectEqual(@as(usize, 200), recv_count);
        try std.testing.expectEqual(@as(u32, 200), res.completion_tokens);
        for (0..200) |i| try std.testing.expectEqual(@as(u32, @intCast(1000 + i)), received[i]);
    }

    // 2. Early client abort: consumer stops at token 7 -> producer wakes up cleanly even under full ring
    {
        var seen: usize = 0;
        const AbortSink = struct {
            cnt: *usize,
            fn cb(ctx_ptr: ?*anyopaque, _: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
                s.cnt.* += 1;
                return s.cnt.* < 7;
            }
        };
        var sink = AbortSink{ .cnt = &seen };
        var job = BatchJob{
            .req = &dummy_req,
            .on_token_ctx = &sink,
            .on_token = AbortSink.cb,
        };
        var prod_stopped_early: bool = false;
        const prod = try std.Thread.spawn(.{}, struct {
            fn run(j: *BatchJob, stopped_early: *bool) void {
                var pushed: u32 = 0;
                for (0..500) |i| {
                    if (!j.pushToken(@intCast(i))) {
                        stopped_early.* = true;
                        break;
                    }
                    pushed += 1;
                }
                j.finish(.{ .completion_tokens = pushed, .finish_reason = .aborted }, null);
            }
        }.run, .{ &job, &prod_stopped_early });

        const res = try job.drainUntilDone();
        prod.join();
        try std.testing.expectEqual(@as(usize, 7), seen);
        try std.testing.expect(prod_stopped_early);
        try std.testing.expectEqual(srv.FinishReason.aborted, res.finish_reason);
    }

    // 3. Error propagation from scheduler thread to HTTP thread
    {
        const NoopSink = struct {
            fn cb(_: ?*anyopaque, _: u32) bool {
                return true;
            }
        };
        var job = BatchJob{
            .req = &dummy_req,
            .on_token_ctx = null,
            .on_token = NoopSink.cb,
        };
        const prod = try std.Thread.spawn(.{}, struct {
            fn run(j: *BatchJob) void {
                j.finish(.{}, error.OutOfPages);
            }
        }.run, .{&job});

        try std.testing.expectError(error.OutOfPages, job.drainUntilDone());
        prod.join();
    }
}

test "P6-L10a multimodal selectBestFreeSlot reuse & PLD owner isolation across batched->solo transitions" {
    const alloc = std.testing.allocator;

    // 1. Multimodal selectBestFreeSlot: warm Image A in slot 0, warm Image B in slot 1.
    //    Turn 2 of Image B with expanded tokens + media digests MUST reuse slot 1 directly
    //    (zero SWA memcpy, preserving Image A in slot 0), whereas empty digests miss block 1.
    {
        const swa_cap = constants.SLIDING_WINDOW + 256;
        var pm = try PagedKvManager.init(alloc, 32, 4, 16, swa_cap);
        defer pm.deinit();
        var pt: [4][16]u32 = @splat(@splat(0));

        // Shared 64-tok system prompt [0..64) + 64-tok image span [64..128) + 32-tok user turn [128..160)
        var mm_toks: [160]u32 = undefined;
        for (0..64) |i| mm_toks[i] = @intCast(500 + i);
        for (64..128) |i| mm_toks[i] = constants.IMAGE_TOKEN_ID;
        for (128..160) |i| mm_toks[i] = @intCast(900 + i);

        const url_a = try alloc.dupe(u8, "data:image/png;base64,SESSION_A_CAT_IMG");
        defer alloc.free(url_a);
        const url_b = try alloc.dupe(u8, "data:image/png;base64,SESSION_B_DOG_IMG");
        defer alloc.free(url_b);
        const att_a = [_]ct.MediaAttachment{.{ .kind = .image, .url = url_a }};
        const att_b = [_]ct.MediaAttachment{.{ .kind = .image, .url = url_b }};
        const img_cnts = [_]usize{64};

        const dig_a = try computeAttachmentDigests(alloc, &mm_toks, &att_a, &img_cnts, &.{}, &.{});
        defer alloc.free(dig_a);
        const dig_b = try computeAttachmentDigests(alloc, &mm_toks, &att_b, &img_cnts, &.{}, &.{});
        defer alloc.free(dig_b);

        // Populate Image A in slot 0 and Image B in slot 1 (using max_batch=2 so only slots 0..1 exist)
        const s_a = pm.selectBestFreeSlot(&mm_toks, dig_a, 2, null).?;
        try std.testing.expectEqual(@as(u32, 0), s_a);
        _ = try pm.prepareSlot(s_a, &mm_toks, dig_a, &pt[s_a], false, false, null);
        _ = try pm.ensurePages(s_a, mm_toks.len, &pt[s_a]);
        try pm.finishSlot(s_a, &mm_toks, dig_a, mm_toks.len, &pt[s_a]);

        const s_b = pm.selectBestFreeSlot(&mm_toks, dig_b, 2, null).?;
        try std.testing.expectEqual(@as(u32, 1), s_b);
        const prep_b1 = try pm.prepareSlot(s_b, &mm_toks, dig_b, &pt[s_b], false, false, null);
        try std.testing.expectEqual(@as(usize, 64), prep_b1.prefix_hit);
        try std.testing.expectEqual(@as(?u32, 0), prep_b1.swa_copy_from);
        _ = try pm.ensurePages(s_b, mm_toks.len, &pt[s_b]);
        try pm.finishSlot(s_b, &mm_toks, dig_b, mm_toks.len, &pt[s_b]);

        // Passing empty digests (the old admitPendingSlots bug) only sees block 0 (tie) and picks slot 0 (evicting Image A!)
        const wrong_slot = pm.selectBestFreeSlot(&mm_toks, &.{}, 2, null).?;
        try std.testing.expectEqual(@as(u32, 0), wrong_slot);

        // Passing the real expanded tokens + dig_b selects slot 1 directly with 128-tok hit & zero SWA copy!
        const right_slot = pm.selectBestFreeSlot(&mm_toks, dig_b, 2, null).?;
        try std.testing.expectEqual(@as(u32, 1), right_slot);
        const prep_b2 = try pm.prepareSlot(right_slot, &mm_toks, dig_b, &pt[right_slot], false, false, null);
        try std.testing.expectEqual(@as(usize, 128), prep_b2.prefix_hit);
        try std.testing.expect(prep_b2.swa_copy_from == null);
        try pm.finishSlot(right_slot, &mm_toks, dig_b, mm_toks.len, &pt[right_slot]);

        // Slot 0 (Image A) MUST still be intact with full 128-tok zero-copy reuse!
        const back_a = pm.selectBestFreeSlot(&mm_toks, dig_a, 2, null).?;
        try std.testing.expectEqual(@as(u32, 0), back_a);
        const prep_a2 = try pm.prepareSlot(back_a, &mm_toks, dig_a, &pt[back_a], false, false, null);
        try std.testing.expectEqual(@as(usize, 128), prep_a2.prefix_hit);
        try std.testing.expect(prep_a2.swa_copy_from == null);
        pm.releaseSlotPins(back_a);
    }

    // 2. PLD owner tracking & resync across solo -> batched -> solo slot transition:
    //    Slot 0 populates `pld` with Request A, then Slot 0 & Slot 1 run batched decode
    //    (clearing `pld_owner`), then Slot 1 becomes solo and calls `syncPldOwner`.
    {
        var pld = try spec_mod.PldMatcher.init(alloc);
        defer pld.deinit();
        var pld_owner: ?u32 = null;

        // Slot 0 runs solo with Request A containing distinctive 4-gram [10, 20, 30, 40 -> 50, 60, 10, 20]
        const req_a = [_]u32{ 10, 20, 30, 40, 50, 60, 10, 20, 30 };
        try EngineBatchScheduler.syncPldOwner(&pld_owner, &pld, 0, &req_a);
        try std.testing.expectEqual(@as(?u32, 0), pld_owner);
        var prop: [4]u32 = undefined;
        try std.testing.expectEqual(@as(usize, 4), pld.propose(40, &prop, 3));
        try std.testing.expectEqualSlices(u32, &.{ 50, 60, 10, 20 }, &prop);

        // Concurrent batch runs -> `stepBatchedDecode` clears `pld_owner`, Slot 1 finishes batched steps
        // with its own verified history containing [700, 701, 702, 703 -> 704, 705, 700, 701]
        pld_owner = null;
        const slot1_verified = [_]u32{ 700, 701, 702, 703, 704, 705, 700, 701, 702 };

        // Slot 1 takes over solo decode -> `syncPldOwner` wipes Request A and indexes Slot 1's history!
        try EngineBatchScheduler.syncPldOwner(&pld_owner, &pld, 1, &slot1_verified);
        try std.testing.expectEqual(@as(?u32, 1), pld_owner);
        try std.testing.expectEqualSlices(u32, &slot1_verified, pld.history.items);

        // Request B's pattern hits cleanly (even though it came from prompt/batched decode),
        // while Request A's suffix [10, 20, 30, 40] is completely purged!
        try std.testing.expectEqual(@as(usize, 4), pld.propose(703, &prop, 3));
        try std.testing.expectEqualSlices(u32, &.{ 704, 705, 700, 701 }, &prop);
        try std.testing.expectEqual(@as(usize, 0), pld.propose(40, &prop, 3));

        // Repeat call while Slot 1 still owns `pld` is an O(1) no-op (does not reset appended tokens)
        try pld.appendTokens(&.{ 703, 704 });
        try EngineBatchScheduler.syncPldOwner(&pld_owner, &pld, 1, &slot1_verified);
        try std.testing.expectEqual(@as(usize, slot1_verified.len + 2), pld.history.items.len);
    }
}

test "Phase 7 P7-L6/P7-L7 config helpers, RadixDraftCache restore bypasses cold cap & target eviction coherence" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(SpecTreeMode.off, try SpecTreeMode.parse("off"));
    try std.testing.expectEqual(SpecTreeMode.on, try SpecTreeMode.parse("on"));
    try std.testing.expectEqual(SpecTreeMode.auto, try SpecTreeMode.parse("auto"));
    try std.testing.expectError(error.InvalidSpecTreeMode, SpecTreeMode.parse("invalid"));

    const cfg_base = EngineConfig{ .metallib_path = "" };
    try std.testing.expectEqual(@as(usize, 9), cfg_base.effectiveMoePrefillMinBatch());
    const cfg_tree = EngineConfig{ .metallib_path = "", .spec_tree_mode = .auto };
    try std.testing.expectEqual(@as(usize, 17), cfg_tree.effectiveMoePrefillMinBatch());
    const cfg_bspec = EngineConfig{ .metallib_path = "", .batched_spec = true };
    try std.testing.expectEqual(@as(usize, 17), cfg_bspec.effectiveMoePrefillMinBatch());
    try std.testing.expect(cfg_bspec.usePagedKv());

    // P7-L7: RadixDraftCache restore on non-owner slot avoids cold-draft truncation cap (prefix_hit == 192 instead of 0!)
    const swa_cap = constants.SLIDING_WINDOW + 256;
    var pm = try PagedKvManager.init(alloc, 32, 4, 16, swa_cap);
    defer pm.deinit();
    var dc = try radix_draft_mod.RadixDraftCache.init(alloc, 64);
    defer dc.deinit();
    var sp = spec_mod.Speculator{
        .allocator = alloc,
        .mode = .dflash2,
        .enable_pld = false,
        .pld = try spec_mod.PldMatcher.init(alloc),
        .rank = 0,
        .world_size = 1,
        .num_draft_slots = 4,
        .num_draft_pool_pages = 64,
    };
    defer sp.pld.deinit();

    var pt: [4][16]u32 = @splat(@splat(0));
    var p220: [220]u32 = undefined;
    for (&p220, 0..) |*t, i| t.* = @intCast(4000 + i);

    _ = try pm.prepareSlotWithDraftCache(0, &p220, &.{}, &pt[0], true, false, &sp, &dc);
    _ = try pm.ensurePagesWithDraftCache(0, p220.len, &pt[0], &dc);
    _ = try pm.commitBlocks(0, &p220, &.{}, &pt[0]);
    for (0..3) |b| {
        const op = try dc.storeMapping(pt[0][b]);
        try std.testing.expect(!op.already_present);
    }
    try pm.finishSlot(0, &p220, &.{}, p220.len, &pt[0]);

    // Non-owner slot 1 with RadixDraftCache MUST recover all 192 tokens (3 pages pinned!) instead of 0!
    const prep_hit = try pm.prepareSlotWithDraftCache(1, &p220, &.{}, &pt[1], true, false, &sp, &dc);
    try std.testing.expectEqual(@as(usize, 192), prep_hit.prefix_hit);
    try std.testing.expect(!prep_hit.draft_reused);
    try std.testing.expectEqual(@as(usize, 0), prep_hit.draft_restore_start_tok);
    try std.testing.expectEqual(@as(usize, 192), prep_hit.draft_restore_end_tok);
    try std.testing.expectEqual(@as(usize, 3), prep_hit.draft_restore_count);
    try std.testing.expectEqual(@as(u32, 3), dc.stats().pinned_pages);
    dc.unpinPages(prep_hit.draft_restore_pages[0..prep_hit.draft_restore_count]);
    try std.testing.expectEqual(@as(u32, 0), dc.stats().pinned_pages);
    pm.invalidateSlot(1);

    // Eviction coherence: allocating a recycled target page in a tiny 3-page pool invalidates its draft mapping!
    var tiny_pm = try PagedKvManager.init(alloc, 3, 2, 8, swa_cap);
    defer tiny_pm.deinit();
    var tiny_dc = try radix_draft_mod.RadixDraftCache.init(alloc, 8);
    defer tiny_dc.deinit();
    var tiny_pt: [2][8]u32 = @splat(@splat(0));
    _ = try tiny_pm.ensurePagesWithDraftCache(0, 192, &tiny_pt[0], &tiny_dc);
    for (0..3) |b| _ = try tiny_dc.storeMapping(tiny_pt[0][b]);
    try tiny_pm.finishSlot(0, p220[0..192], &.{}, 192, &tiny_pt[0]);
    try std.testing.expectEqual(@as(u32, 3), tiny_dc.stats().cached_pages);
    // Slot 1 cold-allocates 1 page (evicting 1 cached target page from tiny_pm.radix) -> tiny_dc MUST invalidate it!
    _ = try tiny_pm.ensurePagesWithDraftCache(1, 64, &tiny_pt[1], &tiny_dc);
    try std.testing.expectEqual(@as(u32, 2), tiny_dc.stats().cached_pages);
    try std.testing.expectEqual(@as(u64, 1), tiny_dc.stats().invalidations);
    tiny_pm.invalidateSlot(1);
}

test "P18-L1 invariant: pickPrefillStep & draftTapRowStart across odd/even/long prompts at chunk=8192" {
    const max_chunk: usize = 8192;
    const swa_cap: usize = constants.SLIDING_WINDOW + 4096; // 6144
    const max_non_v4: usize = swa_cap - constants.SLIDING_WINDOW; // 4096
    const tap_cap: usize = spec_mod.DRAFT_SWA_WINDOW; // 2048
    const prompt_lens = [_]usize{ 1, 511, 1025, 2923, 4096, 5275, 8192, 9000, 10240, 21659, 21679 };
    for (prompt_lens) |plen| {
        const draft_tail_start = plen - @min(plen, tap_cap);
        var pos: usize = 0;
        var ingested: usize = 0;
        while (pos < plen) {
            const rem = plen - pos;
            var step: usize = @min(rem, max_chunk);
            if (step > max_non_v4) {
                step &= ~@as(usize, 1);
            }
            // Every chunk > max_non_v4 MUST be even and have half <= max_non_v4 (prefill_v4 SWA-safe!)
            if (step > max_non_v4) {
                try std.testing.expect((step & 1) == 0);
                try std.testing.expect(step / 2 <= max_non_v4);
            }
            if (pos + step > draft_tail_start) {
                const ov_start = @max(pos, draft_tail_start);
                const tap_base = if (step > tap_cap) (step - tap_cap) else 0;
                const rel = ov_start - pos;
                try std.testing.expect(rel >= tap_base);
                const row_start = rel - tap_base;
                const n_ingest = (pos + step) - ov_start;
                try std.testing.expect(row_start + n_ingest <= tap_cap);
                ingested += n_ingest;
            }
            pos += step;
        }
        try std.testing.expectEqual(@min(plen, tap_cap), ingested);
    }
}
