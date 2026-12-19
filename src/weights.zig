const std = @import("std");
pub const constants = @import("constants.zig");
pub const metal = @import("metal.zig");
pub const arena_mod = @import("arena.zig");
pub const st = @import("safetensors.zig");
const tiger = @import("tiger.zig");

pub const GpuArena = arena_mod.GpuArena;
pub const GpuSlice = arena_mod.GpuSlice;
pub const BudgetPlan = arena_mod.BudgetPlan;

const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
const CLOCK_MONOTONIC: i32 = 6;

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

// ============================================================================
// Exact Numeric Conversions (BF16, FP8 E4M3FN, FP4 E2M1, Norms, Residual Gates)
// ============================================================================

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// IEEE 754 round-to-nearest-even F32 -> BF16 (bit-identical to PyTorch / MLX).
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((bits +% rounding_bias) >> 16);
}

/// Zero-centered norm gain transform: `(1.0 + weight.astype(f32)).astype(bf16)`.
/// Exact match to `mlx_vlm/models/muse_spark/sanitize.py:norm_gain`.
pub inline fn normGainBf16(raw_bf16: u16) u16 {
    return f32ToBf16(1.0 + bf16ToF32(raw_bf16));
}

/// Residual gate coefficients matching `mlx_vlm/models/muse_spark/language.py:residual_gate_coefficients`:
///   w = gate.astype(f32) / 0.3
///   beta = sigmoid(w)
///   alpha = sqrt(clip(sigmoid(-w) * (1.0 + beta), 1e-3, None))
pub const ResidualGateCoeff = struct {
    alpha: f32,
    beta: f32,
};

pub inline fn residualGateCoefficients(gate_bf16: u16) ResidualGateCoeff {
    const w: f32 = bf16ToF32(gate_bf16) / constants.RESIDUAL_GATE_TEMP;
    const beta: f32 = 1.0 / (1.0 + @exp(-w));
    const sig_neg_w: f32 = 1.0 / (1.0 + @exp(w));
    const alpha: f32 = @sqrt(@max(sig_neg_w * (1.0 + beta), constants.RESIDUAL_GATE_EPS));
    return .{ .alpha = alpha, .beta = beta };
}

/// Comptime 256-entry OCP FP8 E4M3FN -> F32 LUT (bias=7, no Inf, 0x7F/0xFF=NaN, max=448.0).
pub const FP8_E4M3_LUT: [256]f32 = blk: {
    @setEvalBranchQuota(4000);
    var table: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const sign = (b >> 7) & 1;
        const exp = (b >> 3) & 0xF;
        const man = b & 0x7;
        var val: f32 = undefined;
        if (exp == 0xF and man == 0x7) {
            val = std.math.nan(f32);
        } else if (exp == 0) {
            val = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        } else {
            const mant: f32 = 1.0 + @as(f32, @floatFromInt(man)) * 0.125;
            const e: i32 = @as(i32, exp) - 7;
            if (e >= 0) {
                val = mant * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(e)));
            } else {
                val = mant / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(-e)));
            }
        }
        table[i] = if (sign != 0) -val else val;
    }
    break :blk table;
};

pub inline fn fp8E4M3ToF32(b: u8) f32 {
    return FP8_E4M3_LUT[b];
}

/// OCP FP8 E4M3FN encoding with round-to-nearest-even and finite clamping to [-448.0, 448.0].
pub fn f32ToFp8E4M3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_bits: u32 = bits & 0x7FFF_FFFF;

    // NaN
    if (abs_bits > 0x7F80_0000) return sign | 0x7F;
    // Clamp >= 448.0 (0x43E0_0000) to max finite E4M3 (0x7E = 448.0)
    if (abs_bits >= 0x43E0_0000) return sign | 0x7E;
    // Zero
    if (abs_bits == 0) return sign;

    const exp_f32: i32 = @as(i32, @intCast((abs_bits >> 23) & 0xFF)) - 127;
    const man_f32: u32 = abs_bits & 0x007F_FFFF;

    // Subnormal E4M3 region: value < 2^-6 (exp_f32 < -6)
    // Subnormals are k * 2^-9 for k in 0..7; k=8 rounds up to normal 0x08 (2^-6).
    if (exp_f32 < -6) {
        if (exp_f32 < -10) return sign; // < 0.5 * 2^-9 -> rounds to 0
        const full_man: u32 = 0x0080_0000 | man_f32; // 1.23 fixed-point * 2^exp_f32
        // Need units of 2^-9 -> shift right by (23 - (exp_f32 + 9)) = 14 - exp_f32
        const shift: u5 = @intCast(14 - exp_f32);
        const q: u32 = full_man >> shift;
        const half: u32 = @as(u32, 1) << (shift - 1);
        const rem: u32 = full_man & ((@as(u32, 1) << shift) - 1);
        const inc: u32 = if (rem > half or (rem == half and (q & 1) != 0)) 1 else 0;
        const rounded: u32 = q + inc;
        return sign | @as(u8, @intCast(rounded)); // 0..8 (8 is 0x08 = smallest normal)
    }

    // Normal E4M3 region: exp_f32 in [-6, 8] -> fp8_exp in [1, 15]
    var fp8_exp: u32 = @intCast(exp_f32 + 7);
    var fp8_man: u32 = man_f32 >> 20; // top 3 bits of 23-bit mantissa
    const rem: u32 = man_f32 & 0x000F_FFFF;
    const half: u32 = 0x0008_0000;
    if (rem > half or (rem == half and (fp8_man & 1) != 0)) {
        fp8_man += 1;
        if (fp8_man == 8) {
            fp8_man = 0;
            fp8_exp += 1;
        }
    }
    if (fp8_exp > 15 or (fp8_exp == 15 and fp8_man >= 7)) {
        return sign | 0x7E;
    }
    return sign | @as(u8, @intCast((fp8_exp << 3) | fp8_man));
}

pub const FP4_E2M1_LUT = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// OCP FP4 E2M1 encoding with round-to-nearest-even (ties to even code).
pub inline fn f32ToFp4E2M1(x: f32) u4 {
    const bits: u32 = @bitCast(x);
    const sign: u4 = if ((bits >> 31) != 0) 8 else 0;
    const ax: f32 = @abs(x);
    const mag: u4 = if (ax <= 0.25)
        0
    else if (ax < 0.75)
        1
    else if (ax <= 1.25)
        2
    else if (ax < 1.75)
        3
    else if (ax <= 2.5)
        4
    else if (ax < 3.5)
        5
    else if (ax <= 5.0)
        6
    else
        7;
    return if (mag == 0) 0 else (sign | mag);
}

/// Interleaves rows of a `(num_heads * head_dim, row_bytes)` tensor from HuggingFace split-half
/// RoPE order `(i, i + head_dim/2)` into Muse Spark neighbor order `(2i, 2i + 1)`.
/// Exact match to `mlx_vlm/models/muse_spark/sanitize.py:interleave_rope_rows`.
pub fn interleaveRopeRows(src: []const u8, dst: []u8, num_rows: usize, row_bytes: usize, head_dim: usize) void {
    tiger.assertAlways(head_dim >= 2 and head_dim % 2 == 0, "interleaveRopeRows head_dim must be even");
    tiger.assertAlways(num_rows % head_dim == 0, "interleaveRopeRows num_rows must be multiple of head_dim");
    tiger.assertEq(usize, src.len, num_rows * row_bytes, "interleaveRopeRows src len");
    tiger.assertEq(usize, dst.len, num_rows * row_bytes, "interleaveRopeRows dst len");

    const num_heads = num_rows / head_dim;
    const half = head_dim / 2;
    for (0..num_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const src_even = (base + i) * row_bytes;
            const src_odd = (base + half + i) * row_bytes;
            const dst_even = (base + 2 * i) * row_bytes;
            const dst_odd = (base + 2 * i + 1) * row_bytes;
            @memcpy(dst[dst_even .. dst_even + row_bytes], src[src_even .. src_even + row_bytes]);
            @memcpy(dst[dst_odd .. dst_odd + row_bytes], src[src_odd .. src_odd + row_bytes]);
        }
    }
}

/// Quantizes `num_rows` BF16 rows of width `cols` to FP8 E4M3FN with per-row F32 scale.
pub fn quantizeBf16RowsToFp8(
    src_bf16: []const u16,
    dst_fp8: []u8,
    dst_scale: []f32,
    num_rows: usize,
    cols: usize,
) void {
    tiger.assertEq(usize, src_bf16.len, num_rows * cols, "quantizeFp8 src len");
    tiger.assertEq(usize, dst_fp8.len, num_rows * cols, "quantizeFp8 dst len");
    tiger.assertEq(usize, dst_scale.len, num_rows, "quantizeFp8 scale len");

    for (0..num_rows) |r| {
        const row_src = src_bf16[r * cols .. (r + 1) * cols];
        const row_dst = dst_fp8[r * cols .. (r + 1) * cols];

        var amax: f32 = 0.0;
        for (row_src) |b| {
            const v = @abs(bf16ToF32(b));
            if (v > amax) amax = v;
        }
        const scale: f32 = if (amax == 0.0) 1.0 else amax / 448.0;
        const inv_scale: f32 = 1.0 / scale;
        dst_scale[r] = scale;

        for (0..cols) |c| {
            row_dst[c] = f32ToFp8E4M3(bf16ToF32(row_src[c]) * inv_scale);
        }
    }
}

/// Quantizes `num_rows` BF16 rows of width `cols` (`cols % 16 == 0`) to ModelOpt NVFP4:
///   - `dst_u8`: `[num_rows, cols / 2]` packed U8 (low nibble = even col, high nibble = odd col)
///   - `dst_scale_fp8`: `[num_rows, cols / 16]` E4M3FN block scales
///   - Given pre-computed tensor/expert `scale2 = global_absmax / (6.0 * 448.0)`
pub fn quantizeBf16RowsToNvfp4(
    src_bf16: []const u16,
    dst_u8: []u8,
    dst_scale_fp8: []u8,
    scale2: f32,
    num_rows: usize,
    cols: usize,
) void {
    tiger.assertAlways(cols % constants.NVFP4_GROUP_SIZE == 0, "NVFP4 cols must be multiple of 16");
    const groups_per_row = cols / constants.NVFP4_GROUP_SIZE;
    const packed_per_row = cols / 2;
    tiger.assertEq(usize, src_bf16.len, num_rows * cols, "quantizeNvfp4 src len");
    tiger.assertEq(usize, dst_u8.len, num_rows * packed_per_row, "quantizeNvfp4 dst len");
    tiger.assertEq(usize, dst_scale_fp8.len, num_rows * groups_per_row, "quantizeNvfp4 scale len");

    const inv_denom: f32 = if (scale2 == 0.0) 0.0 else 1.0 / (6.0 * scale2);

    for (0..num_rows) |r| {
        const row_src = src_bf16[r * cols .. (r + 1) * cols];
        const row_dst = dst_u8[r * packed_per_row .. (r + 1) * packed_per_row];
        const row_sc = dst_scale_fp8[r * groups_per_row .. (r + 1) * groups_per_row];

        for (0..groups_per_row) |g| {
            const g_src = row_src[g * 16 .. (g + 1) * 16];
            var g_amax: f32 = 0.0;
            inline for (0..16) |k| {
                const v = @abs(bf16ToF32(g_src[k]));
                if (v > g_amax) g_amax = v;
            }
            const sc_fp8: u8 = if (g_amax == 0.0 or scale2 == 0.0) 0 else f32ToFp8E4M3(g_amax * inv_denom);
            row_sc[g] = sc_fp8;
            const eff_scale: f32 = fp8E4M3ToF32(sc_fp8) * scale2;
            const inv_eff: f32 = if (eff_scale == 0.0) 0.0 else 1.0 / eff_scale;

            const p_base = g * 8;
            inline for (0..8) |j| {
                const q0: u8 = f32ToFp4E2M1(bf16ToF32(g_src[2 * j]) * inv_eff);
                const q1: u8 = f32ToFp4E2M1(bf16ToF32(g_src[2 * j + 1]) * inv_eff);
                row_dst[p_base + j] = q0 | (q1 << 4);
            }
        }
    }
}

/// Quantizes `num_rows` BF16 rows of width `cols` (`cols % 16 == 0`) to ModelOpt NVFP4
/// with exact per-row `scale2[r] = row_absmax / (6.0 * 448.0)` (parallelized across up to 8 CPU threads).
pub fn quantizeBf16RowsToNvfp4PerRow(
    src_bf16: []const u16,
    dst_u8: []u8,
    dst_scale_fp8: []u8,
    dst_scale2: []f32,
    num_rows: usize,
    cols: usize,
) void {
    tiger.assertAlways(cols % constants.NVFP4_GROUP_SIZE == 0, "NVFP4 per-row cols must be multiple of 16");
    const groups_per_row = cols / constants.NVFP4_GROUP_SIZE;
    const packed_per_row = cols / 2;
    tiger.assertEq(usize, src_bf16.len, num_rows * cols, "quantizeNvfp4PerRow src len");
    tiger.assertEq(usize, dst_u8.len, num_rows * packed_per_row, "quantizeNvfp4PerRow dst len");
    tiger.assertEq(usize, dst_scale_fp8.len, num_rows * groups_per_row, "quantizeNvfp4PerRow scale len");
    tiger.assertEq(usize, dst_scale2.len, num_rows, "quantizeNvfp4PerRow scale2 len");

    const Worker = struct {
        fn runRange(
            s_bf16: []const u16,
            d_u8: []u8,
            d_sc: []u8,
            d_s2: []f32,
            c: usize,
            r0: usize,
            r1: usize,
        ) void {
            const gpr = c / constants.NVFP4_GROUP_SIZE;
            const ppr = c / 2;
            for (r0..r1) |r| {
                const row_src = s_bf16[r * c .. (r + 1) * c];
                const amax = bf16SliceAbsMax(row_src);
                const s2: f32 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
                d_s2[r] = s2;
                quantizeBf16RowsToNvfp4(
                    row_src,
                    d_u8[r * ppr .. (r + 1) * ppr],
                    d_sc[r * gpr .. (r + 1) * gpr],
                    s2,
                    1,
                    c,
                );
            }
        }
    };

    const n_threads: usize = if (num_rows >= 512) 8 else 1;
    if (n_threads == 1) {
        Worker.runRange(src_bf16, dst_u8, dst_scale_fp8, dst_scale2, cols, 0, num_rows);
        return;
    }
    var threads: [8]?std.Thread = @splat(null);
    const chunk = (num_rows + n_threads - 1) / n_threads;
    for (0..n_threads) |t| {
        const r0 = t * chunk;
        const r1 = @min(num_rows, r0 + chunk);
        if (r0 >= r1) break;
        if (t + 1 == n_threads or r1 == num_rows) {
            Worker.runRange(src_bf16, dst_u8, dst_scale_fp8, dst_scale2, cols, r0, r1);
        } else {
            threads[t] = std.Thread.spawn(.{}, Worker.runRange, .{ src_bf16, dst_u8, dst_scale_fp8, dst_scale2, cols, r0, r1 }) catch blk: {
                Worker.runRange(src_bf16, dst_u8, dst_scale_fp8, dst_scale2, cols, r0, r1);
                break :blk null;
            };
        }
    }
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
}

fn bf16SliceAbsMax(src_bf16: []const u16) f32 {
    var amax: f32 = 0.0;
    for (src_bf16) |b| {
        const v = @abs(bf16ToF32(b));
        if (v > amax) amax = v;
    }
    return amax;
}

/// Interleaves NVFP4 E4M3FN block scales from separate `gate_sc[N]` and `up_sc[N]` arrays
/// into `dst_u8x2[2 * N]` with `dst_u8x2[2 * i] = gate_sc[i]` and `dst_u8x2[2 * i + 1] = up_sc[i]`
/// (matching Metal `uchar2(gate_sc, up_sc)` layout `[256, I, H/16, 2]`).
pub fn packInterleavedGateUpScales(gate_sc: []const u8, up_sc: []const u8, dst_u8x2: []u8) void {
    tiger.assertEq(usize, gate_sc.len, up_sc.len, "packInterleavedGateUpScales gate/up len");
    tiger.assertEq(usize, dst_u8x2.len, gate_sc.len * 2, "packInterleavedGateUpScales dst len");
    for (0..gate_sc.len) |i| {
        dst_u8x2[2 * i] = gate_sc[i];
        dst_u8x2[2 * i + 1] = up_sc[i];
    }
}

// ============================================================================
// Weight Data Structures (Unified-Memory GpuSlice Layout)
// ============================================================================

pub const WeightFormat = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    nvfp4 = 2,

    pub fn fromPrecision(mode: constants.PrecisionMode) WeightFormat {
        return switch (mode) {
            .exact => .bf16,
            .fp8 => .fp8,
            .nvfp4 => .nvfp4,
        };
    }
};

pub const LinearWeight = struct {
    format: WeightFormat = .bf16,
    rows: u32 = 0,
    cols: u32 = 0,
    /// BF16: [rows, cols] u16 | FP8: [rows, cols] u8 | NVFP4: [rows, cols/2] u8
    data: GpuSlice = GpuSlice.empty,
    /// BF16: empty | FP8: [rows] f32 | NVFP4: [rows, cols/16] u8 (E4M3)
    scale: GpuSlice = GpuSlice.empty,
    /// BF16/FP8: empty | NVFP4: [1] f32 (ModelOpt multiplicative global scale)
    scale2: GpuSlice = GpuSlice.empty,

    pub fn reserve(plan: *BudgetPlan, fmt: WeightFormat, rows: usize, cols: usize) void {
        switch (fmt) {
            .bf16 => {
                plan.reserveDefault(rows * cols * 2);
            },
            .fp8 => {
                plan.reserveDefault(rows * cols);
                plan.reserveDefault(rows * 4);
            },
            .nvfp4 => {
                tiger.assertAlways(cols % constants.NVFP4_GROUP_SIZE == 0, "NVFP4 LinearWeight cols % 16 == 0");
                plan.reserveDefault(rows * (cols / 2));
                plan.reserveDefault(rows * (cols / constants.NVFP4_GROUP_SIZE));
                plan.reserveDefault(4);
            },
        }
    }

    pub fn allocFrom(arena: *GpuArena, fmt: WeightFormat, rows: usize, cols: usize) LinearWeight {
        return switch (fmt) {
            .bf16 => .{
                .format = .bf16,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .data = arena.allocDefault(rows * cols * 2),
                .scale = GpuSlice.empty,
                .scale2 = GpuSlice.empty,
            },
            .fp8 => .{
                .format = .fp8,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .data = arena.allocDefault(rows * cols),
                .scale = arena.allocDefault(rows * 4),
                .scale2 = GpuSlice.empty,
            },
            .nvfp4 => .{
                .format = .nvfp4,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .data = arena.allocDefault(rows * (cols / 2)),
                .scale = arena.allocDefault(rows * (cols / constants.NVFP4_GROUP_SIZE)),
                .scale2 = arena.allocDefault(4),
            },
        };
    }

    pub fn payloadBytes(fmt: WeightFormat, rows: usize, cols: usize) usize {
        return switch (fmt) {
            .bf16 => rows * cols * 2,
            .fp8 => rows * cols + rows * 4,
            .nvfp4 => rows * (cols / 2) + rows * (cols / constants.NVFP4_GROUP_SIZE) + 4,
        };
    }
};

pub const ExpertWeights = struct {
    format: WeightFormat = .nvfp4,
    num_experts: u32 = constants.NUM_EXPERTS,
    inter_dim: u32 = constants.MOE_INTERMEDIATE_SIZE / 2, // 2048 per TP rank
    hidden_dim: u32 = constants.MOE_HIDDEN_SIZE, // 4096
    fused_gate_up: bool = false,

    // Split layout (default when fused_gate_up == false):
    // gate_proj: [256, 2048, 4096]
    gate_data: GpuSlice = GpuSlice.empty,
    gate_scale: GpuSlice = GpuSlice.empty,
    gate_scale2: GpuSlice = GpuSlice.empty,

    // up_proj: [256, 2048, 4096]
    up_data: GpuSlice = GpuSlice.empty,
    up_scale: GpuSlice = GpuSlice.empty,
    up_scale2: GpuSlice = GpuSlice.empty,

    // P7-L3 co-located fused layout (when fused_gate_up == true, 0 B extra RAM):
    // gate_up_data:   [256, 2, I, H_packed] (BF16: H*2, FP8: H, NVFP4: H/2)
    // gate_up_scale:  NVFP4: [256, I, H/16, 2] uchar2(gate_sc, up_sc) | FP8: [256, 2, I] f32 | BF16: empty
    // gate_up_scale2: NVFP4: [256, 2] f32 = float2(gate_s2, up_s2) | BF16/FP8: empty
    gate_up_data: GpuSlice = GpuSlice.empty,
    gate_up_scale: GpuSlice = GpuSlice.empty,
    gate_up_scale2: GpuSlice = GpuSlice.empty,

    // down_proj: [256, 4096, 2048]
    down_data: GpuSlice = GpuSlice.empty,
    down_scale: GpuSlice = GpuSlice.empty,
    down_scale2: GpuSlice = GpuSlice.empty,

    pub fn reserve(plan: *BudgetPlan, fmt: WeightFormat) void {
        reserveEx(plan, fmt, false);
    }

    pub fn reserveEx(plan: *BudgetPlan, fmt: WeightFormat, fused_gate_up: bool) void {
        reserveExEp(plan, fmt, fused_gate_up, false);
    }

    pub fn reserveExEp(plan: *BudgetPlan, fmt: WeightFormat, fused_gate_up: bool, ep_moe: bool) void {
        const E = if (ep_moe) constants.NUM_EXPERTS / 2 else constants.NUM_EXPERTS;
        const I = if (ep_moe) constants.MOE_INTERMEDIATE_SIZE else constants.MOE_INTERMEDIATE_SIZE / 2;
        const H = constants.MOE_HIDDEN_SIZE; // 4096
        if (fused_gate_up) {
            switch (fmt) {
                .bf16 => {
                    plan.reserveDefault(E * 2 * I * H * 2); // gate_up [256, 2, 2048, 4096] bf16
                    plan.reserveDefault(E * H * I * 2); // down
                },
                .fp8 => {
                    plan.reserveDefault(E * 2 * I * H); // gate_up [256, 2, 2048, 4096] u8
                    plan.reserveDefault(E * 2 * I * 4); // gate_up_scale [256, 2, 2048] f32
                    plan.reserveDefault(E * H * I); // down
                    plan.reserveDefault(E * H * 4); // down_scale
                },
                .nvfp4 => {
                    plan.reserveDefault(E * 2 * I * (H / 2)); // gate_up_u8 [256, 2, 2048, 2048]
                    plan.reserveDefault(E * I * (H / constants.NVFP4_GROUP_SIZE) * 2); // gate_up_scale [256, 2048, 256, 2] uchar2
                    plan.reserveDefault(E * 2 * 4); // gate_up_scale2 [256, 2] f32
                    plan.reserveDefault(E * H * (I / 2)); // down_u8 [256, 4096, 1024]
                    plan.reserveDefault(E * H * (I / constants.NVFP4_GROUP_SIZE)); // down_scale [256, 4096, 128]
                    plan.reserveDefault(E * 4); // down_scale2 [256] f32
                },
            }
            return;
        }
        switch (fmt) {
            .bf16 => {
                plan.reserveDefault(E * I * H * 2); // gate
                plan.reserveDefault(E * I * H * 2); // up
                plan.reserveDefault(E * H * I * 2); // down
            },
            .fp8 => {
                plan.reserveDefault(E * I * H);
                plan.reserveDefault(E * I * 4);
                plan.reserveDefault(E * I * H);
                plan.reserveDefault(E * I * 4);
                plan.reserveDefault(E * H * I);
                plan.reserveDefault(E * H * 4);
            },
            .nvfp4 => {
                plan.reserveDefault(E * I * (H / 2)); // gate_u8 [256, 2048, 2048]
                plan.reserveDefault(E * I * (H / constants.NVFP4_GROUP_SIZE)); // gate_scale [256, 2048, 256]
                plan.reserveDefault(E * 4); // gate_scale2 [256] f32
                plan.reserveDefault(E * I * (H / 2)); // up_u8 [256, 2048, 2048]
                plan.reserveDefault(E * I * (H / constants.NVFP4_GROUP_SIZE)); // up_scale [256, 2048, 256]
                plan.reserveDefault(E * 4); // up_scale2 [256] f32
                plan.reserveDefault(E * H * (I / 2)); // down_u8 [256, 4096, 1024]
                plan.reserveDefault(E * H * (I / constants.NVFP4_GROUP_SIZE)); // down_scale [256, 4096, 128]
                plan.reserveDefault(E * 4); // down_scale2 [256] f32
            },
        }
    }

    pub fn allocFrom(arena: *GpuArena, fmt: WeightFormat) ExpertWeights {
        return allocFromEx(arena, fmt, false);
    }

    pub fn allocFromEx(arena: *GpuArena, fmt: WeightFormat, fused_gate_up: bool) ExpertWeights {
        return allocFromExEp(arena, fmt, fused_gate_up, false);
    }

    pub fn allocFromExEp(arena: *GpuArena, fmt: WeightFormat, fused_gate_up: bool, ep_moe: bool) ExpertWeights {
        const E = if (ep_moe) constants.NUM_EXPERTS / 2 else constants.NUM_EXPERTS;
        const I = if (ep_moe) constants.MOE_INTERMEDIATE_SIZE else constants.MOE_INTERMEDIATE_SIZE / 2;
        const H = constants.MOE_HIDDEN_SIZE;
        if (fused_gate_up) {
            return switch (fmt) {
                .bf16 => .{
                    .format = .bf16,
                    .fused_gate_up = true,
                    .gate_up_data = arena.allocDefault(E * 2 * I * H * 2),
                    .down_data = arena.allocDefault(E * H * I * 2),
                },
                .fp8 => .{
                    .format = .fp8,
                    .fused_gate_up = true,
                    .gate_up_data = arena.allocDefault(E * 2 * I * H),
                    .gate_up_scale = arena.allocDefault(E * 2 * I * 4),
                    .down_data = arena.allocDefault(E * H * I),
                    .down_scale = arena.allocDefault(E * H * 4),
                },
                .nvfp4 => .{
                    .format = .nvfp4,
                    .fused_gate_up = true,
                    .gate_up_data = arena.allocDefault(E * 2 * I * (H / 2)),
                    .gate_up_scale = arena.allocDefault(E * I * (H / constants.NVFP4_GROUP_SIZE) * 2),
                    .gate_up_scale2 = arena.allocDefault(E * 2 * 4),
                    .down_data = arena.allocDefault(E * H * (I / 2)),
                    .down_scale = arena.allocDefault(E * H * (I / constants.NVFP4_GROUP_SIZE)),
                    .down_scale2 = arena.allocDefault(E * 4),
                },
            };
        }
        return switch (fmt) {
            .bf16 => .{
                .format = .bf16,
                .fused_gate_up = false,
                .gate_data = arena.allocDefault(E * I * H * 2),
                .up_data = arena.allocDefault(E * I * H * 2),
                .down_data = arena.allocDefault(E * H * I * 2),
            },
            .fp8 => .{
                .format = .fp8,
                .fused_gate_up = false,
                .gate_data = arena.allocDefault(E * I * H),
                .gate_scale = arena.allocDefault(E * I * 4),
                .up_data = arena.allocDefault(E * I * H),
                .up_scale = arena.allocDefault(E * I * 4),
                .down_data = arena.allocDefault(E * H * I),
                .down_scale = arena.allocDefault(E * H * 4),
            },
            .nvfp4 => .{
                .format = .nvfp4,
                .fused_gate_up = false,
                .gate_data = arena.allocDefault(E * I * (H / 2)),
                .gate_scale = arena.allocDefault(E * I * (H / constants.NVFP4_GROUP_SIZE)),
                .gate_scale2 = arena.allocDefault(E * 4),
                .up_data = arena.allocDefault(E * I * (H / 2)),
                .up_scale = arena.allocDefault(E * I * (H / constants.NVFP4_GROUP_SIZE)),
                .up_scale2 = arena.allocDefault(E * 4),
                .down_data = arena.allocDefault(E * H * (I / 2)),
                .down_scale = arena.allocDefault(E * H * (I / constants.NVFP4_GROUP_SIZE)),
                .down_scale2 = arena.allocDefault(E * 4),
            },
        };
    }

    pub fn payloadBytes(fmt: WeightFormat) usize {
        const E = constants.NUM_EXPERTS;
        const I = constants.MOE_INTERMEDIATE_SIZE / 2;
        const H = constants.MOE_HIDDEN_SIZE;
        return switch (fmt) {
            .bf16 => 3 * (E * I * H * 2),
            .fp8 => 3 * (E * I * H) + 2 * (E * I * 4) + (E * H * 4),
            .nvfp4 => 3 * (E * I * (H / 2)) + 3 * (E * I * (H / constants.NVFP4_GROUP_SIZE)) + 3 * (E * 4),
        };
    }
};

pub const LayerWeights = struct {
    layer_idx: u32 = 0,
    is_full_attention: bool = false,
    is_bf16_expert_layer: bool = false,

    // Zero-centered RMSNorms shifted by +1.0 (FP32 -> BF16)
    input_layernorm: GpuSlice = GpuSlice.empty, // [8192] BF16
    pre_feedforward_layernorm: GpuSlice = GpuSlice.empty, // [8192] BF16
    post_feedforward_layernorm: GpuSlice = GpuSlice.empty, // [8192] BF16
    pre_expert_norm: GpuSlice = GpuSlice.empty, // [4096] BF16
    post_expert_norm: GpuSlice = GpuSlice.empty, // [4096] BF16

    // Pre-computed FP32 residual gate coefficients
    add_attn_alpha: GpuSlice = GpuSlice.empty, // [8192] F32
    add_attn_beta: GpuSlice = GpuSlice.empty, // [8192] F32
    add_ffn_alpha: GpuSlice = GpuSlice.empty, // [8192] F32
    add_ffn_beta: GpuSlice = GpuSlice.empty, // [8192] F32

    // Attention projections (TP=2 sharded)
    qkvg_proj: LinearWeight = .{}, // [9216, 8192] per rank (Q & K RoPE-interleaved)
    o_proj: LinearWeight = .{}, // [8192, 4096] per rank

    // MoE router (always FP32)
    router_weight: GpuSlice = GpuSlice.empty, // [256, 8192] F32
    router_bias: GpuSlice = GpuSlice.empty, // [256] F32

    // MoE compression projections: full [4096, 8192] & [8192, 4096] by default
    // (or [2048, 8192] & [4096, 4096] when `opts.shard_expert_projs == true`)
    pre_expert_proj: LinearWeight = .{},
    post_expert_proj: LinearWeight = .{},

    // 256 routed experts (TP=2 intermediate-sharded)
    experts: ExpertWeights = .{},
};

pub const VisionLayerWeights = struct {
    norm1_weight: GpuSlice = GpuSlice.empty, // [1536] BF16
    norm1_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
    norm2_weight: GpuSlice = GpuSlice.empty, // [1536] BF16
    norm2_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
    qkv_weight: GpuSlice = GpuSlice.empty, // [4608, 1536] BF16 (Q & K RoPE-interleaved, head_dim=96)
    qkv_bias: GpuSlice = GpuSlice.empty, // [4608] BF16 (Q & K RoPE-interleaved, head_dim=96)
    proj_weight: GpuSlice = GpuSlice.empty, // [1536, 1536] BF16
    proj_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
    fc1_weight: GpuSlice = GpuSlice.empty, // [8960, 1536] BF16
    fc1_bias: GpuSlice = GpuSlice.empty, // [8960] BF16
    fc2_weight: GpuSlice = GpuSlice.empty, // [1536, 8960] BF16
    fc2_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
};

pub const VisionWeights = struct {
    patch_embedding: GpuSlice = GpuSlice.empty, // [1536, 1176] BF16
    position_embedding_table: GpuSlice = GpuSlice.empty, // [1024, 1536] BF16
    ln_pre_weight: GpuSlice = GpuSlice.empty, // [1536] BF16
    ln_pre_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
    ln_post_weight: GpuSlice = GpuSlice.empty, // [1536] BF16
    ln_post_bias: GpuSlice = GpuSlice.empty, // [1536] BF16
    layers: [constants.VISION_LAYERS]VisionLayerWeights = @splat(.{}),
    adapter_fc1: GpuSlice = GpuSlice.empty, // [4096, 6144] BF16
    adapter_fc2: GpuSlice = GpuSlice.empty, // [4096, 4096] BF16
    vision_projection: GpuSlice = GpuSlice.empty, // [8192, 4096] BF16
};

pub const AudioConvBlockWeights = struct {
    conv_weight: GpuSlice = GpuSlice.empty, // [width, 7] BF16 (contiguous from [width, 1, 7])
    conv_bias: GpuSlice = GpuSlice.empty, // [width] BF16
    norm_weight: GpuSlice = GpuSlice.empty, // [width] BF16
    fc1_weight: GpuSlice = GpuSlice.empty, // [4*width, width] BF16
    fc1_bias: GpuSlice = GpuSlice.empty, // [4*width] BF16
    fc2_weight: GpuSlice = GpuSlice.empty, // [width, 4*width] BF16
    fc2_bias: GpuSlice = GpuSlice.empty, // [width] BF16
};

pub const AudioStageWeights = struct {
    patch_proj_weight: GpuSlice = GpuSlice.empty, // [width, in_ch * patch_size] BF16
    patch_proj_bias: GpuSlice = GpuSlice.empty, // [width] BF16
    patch_norm_weight: GpuSlice = GpuSlice.empty, // [width] BF16
    conv_blocks: [2]AudioConvBlockWeights = @splat(.{}),
};

pub const AudioWeights = struct {
    stages: [constants.AUDIO_STAGES]AudioStageWeights = @splat(.{}),
    norm_weight: GpuSlice = GpuSlice.empty, // [2048] BF16
    proj_weight: GpuSlice = GpuSlice.empty, // [8192, 2048] BF16
    proj_bias: GpuSlice = GpuSlice.empty, // [8192] BF16
    post_proj_norm_weight: GpuSlice = GpuSlice.empty, // [8192] BF16
};

pub const LoadOptions = struct {
    rank: u32 = 0,
    world_size: u32 = 2,
    precision: constants.PrecisionMode = .exact,
    /// Load Vision (50-layer ViT) & Audio (4-stage pyramid) on rank == 0 only.
    load_multimodal: bool = true,
    /// Load `embed_tokens` on this rank (default true = replicated on both ranks; set false on rank 1 for rank-0-only).
    load_embed_tokens: bool = true,
    /// False (default): store full `pre_expert_proj [4096, 8192]` and `post_expert_proj [8192, 4096]`
    /// so runtime can dynamically slice `[r*2048..(r+1)*2048]` for decode vs full for prefill.
    /// True: store pre-sharded `[2048, 8192]` and `[4096, 4096]`.
    shard_expert_projs: bool = false,
    /// Phase 7A Lever P7-L3: co-locate each expert's `[gate; up]` weights & interleaved `uchar2` scales
    /// (0 B extra GPU RAM; default false preserves split memory layout for clean A/B comparison).
    fused_moe_gate_up: bool = false,
    /// Move 37 Whole-Expert EP=2: each rank loads 128 whole interleaved experts (e_global = le*2 + rank, full I=4096).
    ep_moe: bool = false,
    /// Optional cap on number of language layers to load (e.g. `2` for fast unit/integration tests).
    load_layer_limit: ?usize = null,
    /// Worker thread count for parallel `pread` + transform + quantization.
    num_threads: usize = 8,
    /// Maximum single Metal slab size (default 16 GiB).
    max_slab_bytes: usize = arena_mod.DEFAULT_SLAB_BYTES,
    /// Phase 11 Lever P11-L2: optional GPU first-touch callback invoked immediately after
    /// `arena.commit(ctx)` and BEFORE CPU `pread` threads fault physical pages (prevents
    /// single-die UltraFusion NUMA page placement).
    first_touch_ctx: ?*const anyopaque = null,
    first_touch_fn: ?*const fn (?*const anyopaque, *metal.Context, *const GpuArena) anyerror!void = null,
    /// Print progress summary to stderr.
    verbose: bool = true,
};

pub const BudgetReport = struct {
    plan: BudgetPlan,
    num_layers: usize,
    total_slab_bytes: usize,
    payload_bytes: usize,
    embed_bytes: usize,
    lm_head_bytes: usize,
    dense_layers_bytes: usize,
    expert_bf16_layers_bytes: usize,
    expert_nvfp4_layers_bytes: usize,
    vision_bytes: usize,
    audio_bytes: usize,
};

pub const ModelWeights = struct {
    arena: GpuArena,
    rank: u32,
    world_size: u32,
    precision: constants.PrecisionMode,
    shard_expert_projs: bool,
    fused_moe_gate_up: bool = false,
    ep_moe: bool = false,
    num_loaded_layers: usize,

    embed_tokens: GpuSlice = GpuSlice.empty, // [202048, 8192] BF16 (replicated or rank-0)
    final_norm: GpuSlice = GpuSlice.empty, // [8192] BF16 (NOT shifted)
    lm_head: LinearWeight = .{}, // [101024, 8192] per rank

    layers: [constants.NUM_LAYERS]LayerWeights = @splat(.{}),

    vision: ?VisionWeights = null,
    audio: ?AudioWeights = null,

    pub fn deinit(self: *ModelWeights, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
        self.vision = null;
        self.audio = null;
        self.num_loaded_layers = 0;
    }
};

// ============================================================================
// Exact Dry-Run Budget Planner (Zero Metal / Zero Disk)
// ============================================================================

fn audioStageInDim(stage: usize) usize {
    const in_ch: usize = if (stage == 0) 1 else constants.AUDIO_HIDDEN_SIZES[stage - 1];
    return in_ch * constants.AUDIO_PATCH_SIZES[stage];
}

/// Computes the exact unified-memory slab plan and per-component byte breakdown
/// for `opts` without allocating any Metal buffers or reading shard data.
pub fn planBudget(opts: LoadOptions) BudgetReport {
    tiger.assertAlways(opts.world_size == 2, "TP world_size must be 2");
    tiger.assertAlways(opts.rank < opts.world_size, "rank must be 0 or 1");

    const num_layers = if (opts.load_layer_limit) |lim| @min(lim, constants.NUM_LAYERS) else constants.NUM_LAYERS;
    const dense_fmt = WeightFormat.fromPrecision(opts.precision);
    const H = constants.HIDDEN_SIZE;
    const MH = constants.MOE_HIDDEN_SIZE;
    const qkvg_rows: usize = constants.QKVG_DIM / 2; // 9216
    const o_cols: usize = constants.Q_DIM / 2; // 4096
    const lm_rows: usize = constants.VOCAB_SIZE / 2; // 101024
    const pre_exp_rows: usize = if (opts.shard_expert_projs) MH / 2 else MH;
    const post_exp_rows: usize = if (opts.shard_expert_projs) H / 2 else H;

    var plan = BudgetPlan.init(opts.max_slab_bytes);
    var rep = BudgetReport{
        .plan = undefined,
        .num_layers = num_layers,
        .total_slab_bytes = 0,
        .payload_bytes = 0,
        .embed_bytes = 0,
        .lm_head_bytes = 0,
        .dense_layers_bytes = 0,
        .expert_bf16_layers_bytes = 0,
        .expert_nvfp4_layers_bytes = 0,
        .vision_bytes = 0,
        .audio_bytes = 0,
    };

    // 1. Non-layer language tensors
    if (opts.load_embed_tokens) {
        const b = constants.VOCAB_SIZE * H * 2;
        plan.reserveDefault(b);
        rep.embed_bytes = b;
    }
    plan.reserveDefault(H * 2); // final_norm
    rep.dense_layers_bytes += H * 2;

    LinearWeight.reserve(&plan, dense_fmt, lm_rows, H);
    rep.lm_head_bytes = LinearWeight.payloadBytes(dense_fmt, lm_rows, H);

    // 2. Transformer layers
    for (0..num_layers) |l| {
        const before = plan.payload_bytes;
        // 5 zero-centered norms (BF16)
        plan.reserveDefault(H * 2); // input_layernorm
        plan.reserveDefault(H * 2); // pre_feedforward_layernorm
        plan.reserveDefault(H * 2); // post_feedforward_layernorm
        plan.reserveDefault(MH * 2); // pre_expert_norm
        plan.reserveDefault(MH * 2); // post_expert_norm

        // 4 residual gate FP32 vectors
        plan.reserveDefault(H * 4); // add_attn_alpha
        plan.reserveDefault(H * 4); // add_attn_beta
        plan.reserveDefault(H * 4); // add_ffn_alpha
        plan.reserveDefault(H * 4); // add_ffn_beta

        // Attention projections
        LinearWeight.reserve(&plan, dense_fmt, qkvg_rows, H);
        LinearWeight.reserve(&plan, dense_fmt, H, o_cols);

        // Router
        plan.reserveDefault(constants.NUM_EXPERTS * H * 4);
        plan.reserveDefault(constants.NUM_EXPERTS * 4);

        // Expert compression projections
        LinearWeight.reserve(&plan, dense_fmt, pre_exp_rows, H);
        LinearWeight.reserve(&plan, dense_fmt, post_exp_rows, MH);

        rep.dense_layers_bytes += (plan.payload_bytes - before);

        // Routed experts: L0 & L61 follow `precision`, L1..L60 ALWAYS official NVFP4
        if (constants.isBf16ExpertLayer(l)) {
            ExpertWeights.reserveExEp(&plan, dense_fmt, opts.fused_moe_gate_up, opts.ep_moe);
            rep.expert_bf16_layers_bytes += ExpertWeights.payloadBytes(dense_fmt);
        } else {
            ExpertWeights.reserveExEp(&plan, .nvfp4, opts.fused_moe_gate_up, opts.ep_moe);
            rep.expert_nvfp4_layers_bytes += ExpertWeights.payloadBytes(.nvfp4);
        }
    }

    // 3. Multimodal towers (Rank 0 only)
    if (opts.rank == 0 and opts.load_multimodal) {
        const v_before = plan.payload_bytes;
        const VH = constants.VISION_HIDDEN;
        const VI = constants.VISION_INTERMEDIATE;
        const patch_dim = 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE * constants.VISION_TEMPORAL_PATCH; // 1176

        plan.reserveDefault(VH * patch_dim * 2); // patch_embedding
        plan.reserveDefault(constants.VISION_POS_GRID * constants.VISION_POS_GRID * VH * 2); // position_embedding_table
        plan.reserveDefault(VH * 2); // ln_pre_weight
        plan.reserveDefault(VH * 2); // ln_pre_bias
        plan.reserveDefault(VH * 2); // ln_post_weight
        plan.reserveDefault(VH * 2); // ln_post_bias

        for (0..constants.VISION_LAYERS) |_| {
            plan.reserveDefault(VH * 2); // norm1_weight
            plan.reserveDefault(VH * 2); // norm1_bias
            plan.reserveDefault(VH * 2); // norm2_weight
            plan.reserveDefault(VH * 2); // norm2_bias
            plan.reserveDefault(3 * VH * VH * 2); // qkv_weight
            plan.reserveDefault(3 * VH * 2); // qkv_bias
            plan.reserveDefault(VH * VH * 2); // proj_weight
            plan.reserveDefault(VH * 2); // proj_bias
            plan.reserveDefault(VI * VH * 2); // fc1_weight
            plan.reserveDefault(VI * 2); // fc1_bias
            plan.reserveDefault(VH * VI * 2); // fc2_weight
            plan.reserveDefault(VH * 2); // fc2_bias
        }

        plan.reserveDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_OUT_HIDDEN * 2); // adapter_fc1
        plan.reserveDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_ADAPTER_HIDDEN * 2); // adapter_fc2
        plan.reserveDefault(H * constants.VISION_ADAPTER_HIDDEN * 2); // vision_projection
        rep.vision_bytes = plan.payload_bytes - v_before;

        const a_before = plan.payload_bytes;
        for (0..constants.AUDIO_STAGES) |s| {
            const W = constants.AUDIO_HIDDEN_SIZES[s];
            const in_dim = audioStageInDim(s);
            const mlp_inter = W * 4;
            plan.reserveDefault(W * in_dim * 2); // patch_proj_weight
            plan.reserveDefault(W * 2); // patch_proj_bias
            plan.reserveDefault(W * 2); // patch_norm_weight
            for (0..2) |_| {
                plan.reserveDefault(W * constants.AUDIO_CONV_KERNEL * 2); // conv_weight [W, 7]
                plan.reserveDefault(W * 2); // conv_bias
                plan.reserveDefault(W * 2); // norm_weight
                plan.reserveDefault(mlp_inter * W * 2); // fc1_weight
                plan.reserveDefault(mlp_inter * 2); // fc1_bias
                plan.reserveDefault(W * mlp_inter * 2); // fc2_weight
                plan.reserveDefault(W * 2); // fc2_bias
            }
        }
        const a_last = constants.AUDIO_HIDDEN_SIZES[constants.AUDIO_STAGES - 1]; // 2048
        plan.reserveDefault(a_last * 2); // norm_weight
        plan.reserveDefault(H * a_last * 2); // proj_weight
        plan.reserveDefault(H * 2); // proj_bias
        plan.reserveDefault(H * 2); // post_proj_norm_weight
        rep.audio_bytes = plan.payload_bytes - a_before;
    }

    rep.plan = plan;
    rep.payload_bytes = plan.payload_bytes;
    rep.total_slab_bytes = plan.totalSlabBytes();
    return rep;
}

// ============================================================================
// Deterministic Pre-Allocation of ModelWeights from GpuArena
// ============================================================================

fn allocateWeightsLayout(weights: *ModelWeights, opts: LoadOptions) void {
    const a = &weights.arena;
    const dense_fmt = WeightFormat.fromPrecision(opts.precision);
    const H = constants.HIDDEN_SIZE;
    const MH = constants.MOE_HIDDEN_SIZE;
    const qkvg_rows: usize = constants.QKVG_DIM / 2;
    const o_cols: usize = constants.Q_DIM / 2;
    const lm_rows: usize = constants.VOCAB_SIZE / 2;
    const pre_exp_rows: usize = if (opts.shard_expert_projs) MH / 2 else MH;
    const post_exp_rows: usize = if (opts.shard_expert_projs) H / 2 else H;

    if (opts.load_embed_tokens) {
        weights.embed_tokens = a.allocDefault(constants.VOCAB_SIZE * H * 2);
    }
    weights.final_norm = a.allocDefault(H * 2);
    weights.lm_head = LinearWeight.allocFrom(a, dense_fmt, lm_rows, H);

    for (0..weights.num_loaded_layers) |l| {
        var lw = &weights.layers[l];
        lw.layer_idx = @intCast(l);
        lw.is_full_attention = constants.isFullAttentionLayer(l);
        lw.is_bf16_expert_layer = constants.isBf16ExpertLayer(l);

        lw.input_layernorm = a.allocDefault(H * 2);
        lw.pre_feedforward_layernorm = a.allocDefault(H * 2);
        lw.post_feedforward_layernorm = a.allocDefault(H * 2);
        lw.pre_expert_norm = a.allocDefault(MH * 2);
        lw.post_expert_norm = a.allocDefault(MH * 2);

        lw.add_attn_alpha = a.allocDefault(H * 4);
        lw.add_attn_beta = a.allocDefault(H * 4);
        lw.add_ffn_alpha = a.allocDefault(H * 4);
        lw.add_ffn_beta = a.allocDefault(H * 4);

        lw.qkvg_proj = LinearWeight.allocFrom(a, dense_fmt, qkvg_rows, H);
        lw.o_proj = LinearWeight.allocFrom(a, dense_fmt, H, o_cols);

        lw.router_weight = a.allocDefault(constants.NUM_EXPERTS * H * 4);
        lw.router_bias = a.allocDefault(constants.NUM_EXPERTS * 4);

        lw.pre_expert_proj = LinearWeight.allocFrom(a, dense_fmt, pre_exp_rows, H);
        lw.post_expert_proj = LinearWeight.allocFrom(a, dense_fmt, post_exp_rows, MH);

        if (lw.is_bf16_expert_layer) {
            lw.experts = ExpertWeights.allocFromExEp(a, dense_fmt, opts.fused_moe_gate_up, opts.ep_moe);
        } else {
            lw.experts = ExpertWeights.allocFromExEp(a, .nvfp4, opts.fused_moe_gate_up, opts.ep_moe);
        }
    }

    if (opts.rank == 0 and opts.load_multimodal) {
        const VH = constants.VISION_HIDDEN;
        const VI = constants.VISION_INTERMEDIATE;
        const patch_dim = 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE * constants.VISION_TEMPORAL_PATCH;

        var vw = VisionWeights{};
        vw.patch_embedding = a.allocDefault(VH * patch_dim * 2);
        vw.position_embedding_table = a.allocDefault(constants.VISION_POS_GRID * constants.VISION_POS_GRID * VH * 2);
        vw.ln_pre_weight = a.allocDefault(VH * 2);
        vw.ln_pre_bias = a.allocDefault(VH * 2);
        vw.ln_post_weight = a.allocDefault(VH * 2);
        vw.ln_post_bias = a.allocDefault(VH * 2);

        for (0..constants.VISION_LAYERS) |vl| {
            var b = &vw.layers[vl];
            b.norm1_weight = a.allocDefault(VH * 2);
            b.norm1_bias = a.allocDefault(VH * 2);
            b.norm2_weight = a.allocDefault(VH * 2);
            b.norm2_bias = a.allocDefault(VH * 2);
            b.qkv_weight = a.allocDefault(3 * VH * VH * 2);
            b.qkv_bias = a.allocDefault(3 * VH * 2);
            b.proj_weight = a.allocDefault(VH * VH * 2);
            b.proj_bias = a.allocDefault(VH * 2);
            b.fc1_weight = a.allocDefault(VI * VH * 2);
            b.fc1_bias = a.allocDefault(VI * 2);
            b.fc2_weight = a.allocDefault(VH * VI * 2);
            b.fc2_bias = a.allocDefault(VH * 2);
        }

        vw.adapter_fc1 = a.allocDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_OUT_HIDDEN * 2);
        vw.adapter_fc2 = a.allocDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_ADAPTER_HIDDEN * 2);
        vw.vision_projection = a.allocDefault(H * constants.VISION_ADAPTER_HIDDEN * 2);
        weights.vision = vw;

        var aw = AudioWeights{};
        for (0..constants.AUDIO_STAGES) |s| {
            const W = constants.AUDIO_HIDDEN_SIZES[s];
            const in_dim = audioStageInDim(s);
            const mlp_inter = W * 4;
            var stw = &aw.stages[s];
            stw.patch_proj_weight = a.allocDefault(W * in_dim * 2);
            stw.patch_proj_bias = a.allocDefault(W * 2);
            stw.patch_norm_weight = a.allocDefault(W * 2);
            for (0..2) |cb| {
                stw.conv_blocks[cb] = .{
                    .conv_weight = a.allocDefault(W * constants.AUDIO_CONV_KERNEL * 2),
                    .conv_bias = a.allocDefault(W * 2),
                    .norm_weight = a.allocDefault(W * 2),
                    .fc1_weight = a.allocDefault(mlp_inter * W * 2),
                    .fc1_bias = a.allocDefault(mlp_inter * 2),
                    .fc2_weight = a.allocDefault(W * mlp_inter * 2),
                    .fc2_bias = a.allocDefault(W * 2),
                };
            }
        }
        const a_last = constants.AUDIO_HIDDEN_SIZES[constants.AUDIO_STAGES - 1];
        aw.norm_weight = a.allocDefault(a_last * 2);
        aw.proj_weight = a.allocDefault(H * a_last * 2);
        aw.proj_bias = a.allocDefault(H * 2);
        aw.post_proj_norm_weight = a.allocDefault(H * 2);
        weights.audio = aw;
    }
}

// ============================================================================
// Tensor Loading Helpers (TP-Sharded Direct pread + Sanitization + Quantization)
// ============================================================================

/// Scratch buffer capacity per worker thread (16 MiB — holds 1 full BF16 expert slice or 1024 rows of [*, 8192]).
const WORKER_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

fn loadZeroCenteredNorm(store: *const st.SafetensorsStore, name: []const u8, dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    tiger.assertEq(st.DType, info.dtype, .BF16, "zero-centered norm dtype must be BF16");
    tiger.assertEq(usize, info.nbytes(), dst.size, "zero-centered norm byte size");
    try store.readTensorFull(info, scratch[0..dst.size]);

    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..dst.size]));
    const dst_u16 = dst.asSlice(u16);
    for (0..dst_u16.len) |i| {
        dst_u16[i] = normGainBf16(src_u16[i]);
    }
}

fn loadResidualGate(store: *const st.SafetensorsStore, name: []const u8, alpha_dst: GpuSlice, beta_dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    tiger.assertEq(st.DType, info.dtype, .BF16, "residual gate dtype must be BF16");
    const n = info.numel();
    tiger.assertEq(usize, alpha_dst.size, n * 4, "residual gate alpha size");
    tiger.assertEq(usize, beta_dst.size, n * 4, "residual gate beta size");
    try store.readTensorFull(info, scratch[0..info.nbytes()]);

    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..info.nbytes()]));
    const a_out = alpha_dst.asSlice(f32);
    const b_out = beta_dst.asSlice(f32);
    for (0..n) |i| {
        const c = residualGateCoefficients(src_u16[i]);
        a_out[i] = c.alpha;
        b_out[i] = c.beta;
    }
}

/// Loads a contiguous row range `[start_row .. start_row + num_rows]` of a BF16 2D weight into a `LinearWeight`
/// (supporting BF16, FP8, and NVFP4 streaming via `scratch`).
fn loadRowSlicedLinear(
    store: *const st.SafetensorsStore,
    info: st.TensorInfo,
    start_row: usize,
    num_rows: usize,
    dst: *const LinearWeight,
    dst_row_offset: usize,
    nvfp4_scale2: ?f32,
    scratch: []u8,
) !void {
    tiger.assertEq(st.DType, info.dtype, .BF16, "linear weight must be BF16");
    const cols: usize = dst.cols;
    tiger.assertEq(usize, info.shape[1], cols, "linear cols match");
    const row_bytes = cols * 2;

    switch (dst.format) {
        .bf16 => {
            const byte_off = dst_row_offset * row_bytes;
            try store.readRows(info, start_row, num_rows, dst.data.asBytes()[byte_off .. byte_off + num_rows * row_bytes]);
        },
        .fp8 => {
            const rows_per_chunk = @max(@as(usize, 1), scratch.len / row_bytes);
            var done: usize = 0;
            while (done < num_rows) {
                const batch = @min(rows_per_chunk, num_rows - done);
                const buf = scratch[0 .. batch * row_bytes];
                try store.readRows(info, start_row + done, batch, buf);

                const src_u16: []const u16 = @ptrCast(@alignCast(buf));
                const dst_r = dst_row_offset + done;
                quantizeBf16RowsToFp8(
                    src_u16,
                    dst.data.asBytes()[dst_r * cols .. (dst_r + batch) * cols],
                    dst.scale.asSlice(f32)[dst_r .. dst_r + batch],
                    batch,
                    cols,
                );
                done += batch;
            }
        },
        .nvfp4 => {
            const rows_per_chunk = @max(@as(usize, 1), scratch.len / row_bytes);
            const scale2: f32 = if (nvfp4_scale2) |s2| s2 else blk: {
                // Pass 1: find global absmax across [start_row .. start_row + num_rows]
                var amax: f32 = 0.0;
                var done: usize = 0;
                while (done < num_rows) {
                    const batch = @min(rows_per_chunk, num_rows - done);
                    const buf = scratch[0 .. batch * row_bytes];
                    try store.readRows(info, start_row + done, batch, buf);
                    const src_u16: []const u16 = @ptrCast(@alignCast(buf));
                    const local_max = bf16SliceAbsMax(src_u16);
                    if (local_max > amax) amax = local_max;
                    done += batch;
                }
                const s2: f32 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
                dst.scale2.asSlice(f32)[0] = s2;
                break :blk s2;
            };

            // Pass 2: quantize rows directly into GpuSlice
            const packed_row = cols / 2;
            const scale_row = cols / constants.NVFP4_GROUP_SIZE;
            var done: usize = 0;
            while (done < num_rows) {
                const batch = @min(rows_per_chunk, num_rows - done);
                const buf = scratch[0 .. batch * row_bytes];
                try store.readRows(info, start_row + done, batch, buf);
                const src_u16: []const u16 = @ptrCast(@alignCast(buf));
                const dst_r = dst_row_offset + done;
                quantizeBf16RowsToNvfp4(
                    src_u16,
                    dst.data.asBytes()[dst_r * packed_row .. (dst_r + batch) * packed_row],
                    dst.scale.asBytes()[dst_r * scale_row .. (dst_r + batch) * scale_row],
                    scale2,
                    batch,
                    cols,
                );
                done += batch;
            }
        },
    }
}

/// Loads fused TP-sharded `qkvg_proj` (`[9216, 8192]` per rank) with Q and K RoPE rows interleaved
/// `(2i, 2i+1)` for `head_dim = 64` (exact match to `sanitize.py:interleave_rope_rows`).
fn loadQkvgProj(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    dst: *const LinearWeight,
    scratch: []u8,
) !void {
    const H = constants.HIDDEN_SIZE;
    const head_dim = constants.HEAD_DIM; // 64
    const row_bytes = H * 2; // 16 KiB
    const q_rows: usize = constants.Q_DIM / 2; // 4096
    const kv_rows: usize = constants.KV_DIM / 2; // 512

    var name_buf: [128]u8 = undefined;
    const q_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{layer}) catch unreachable);
    const k_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{layer}) catch unreachable);
    const v_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{layer}) catch unreachable);
    const g_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{layer}) catch unreachable);

    const Seg = struct {
        info: st.TensorInfo,
        src_start: usize,
        dst_start: usize,
        num_rows: usize,
        interleave: bool,
    };
    const r_usize: usize = rank;
    const segs = [4]Seg{
        .{ .info = q_info, .src_start = r_usize * q_rows, .dst_start = 0, .num_rows = q_rows, .interleave = true },
        .{ .info = k_info, .src_start = r_usize * kv_rows, .dst_start = q_rows, .num_rows = kv_rows, .interleave = true },
        .{ .info = v_info, .src_start = r_usize * kv_rows, .dst_start = q_rows + kv_rows, .num_rows = kv_rows, .interleave = false },
        .{ .info = g_info, .src_start = r_usize * q_rows, .dst_start = q_rows + 2 * kv_rows, .num_rows = q_rows, .interleave = false },
    };

    // For NVFP4, compute global absmax across all 4 segments first (row permutation preserves absmax!).
    var nvfp4_scale2: f32 = 1.0;
    if (dst.format == .nvfp4) {
        const rows_per_chunk = @max(@as(usize, 1), scratch.len / row_bytes);
        var amax: f32 = 0.0;
        for (segs) |seg| {
            var done: usize = 0;
            while (done < seg.num_rows) {
                const batch = @min(rows_per_chunk, seg.num_rows - done);
                const buf = scratch[0 .. batch * row_bytes];
                try store.readRows(seg.info, seg.src_start + done, batch, buf);
                const m = bf16SliceAbsMax(@ptrCast(@alignCast(buf)));
                if (m > amax) amax = m;
                done += batch;
            }
        }
        nvfp4_scale2 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
        dst.scale2.asSlice(f32)[0] = nvfp4_scale2;
    }

    // Half of scratch for raw read, half for interleaved rows (aligned to head_dim multiples).
    const half_scratch = scratch.len / 2;
    const heads_per_chunk = @max(@as(usize, 1), half_scratch / (head_dim * row_bytes));
    const head_chunk_rows = heads_per_chunk * head_dim;

    for (segs) |seg| {
        if (!seg.interleave) {
            try loadRowSlicedLinear(store, seg.info, seg.src_start, seg.num_rows, dst, seg.dst_start, nvfp4_scale2, scratch);
            continue;
        }

        // Interleave in whole-head chunks (64 rows = 1 MiB/head)
        var done: usize = 0;
        while (done < seg.num_rows) {
            const batch = @min(head_chunk_rows, seg.num_rows - done);
            const nbytes = batch * row_bytes;
            const raw_buf = scratch[0..nbytes];
            try store.readRows(seg.info, seg.src_start + done, batch, raw_buf);

            const dst_r = seg.dst_start + done;
            switch (dst.format) {
                .bf16 => {
                    const out_bytes = dst.data.asBytes()[dst_r * row_bytes .. (dst_r + batch) * row_bytes];
                    interleaveRopeRows(raw_buf, out_bytes, batch, row_bytes, head_dim);
                },
                .fp8 => {
                    const ilv_buf = scratch[half_scratch .. half_scratch + nbytes];
                    interleaveRopeRows(raw_buf, ilv_buf, batch, row_bytes, head_dim);
                    quantizeBf16RowsToFp8(
                        @ptrCast(@alignCast(ilv_buf)),
                        dst.data.asBytes()[dst_r * H .. (dst_r + batch) * H],
                        dst.scale.asSlice(f32)[dst_r .. dst_r + batch],
                        batch,
                        H,
                    );
                },
                .nvfp4 => {
                    const ilv_buf = scratch[half_scratch .. half_scratch + nbytes];
                    interleaveRopeRows(raw_buf, ilv_buf, batch, row_bytes, head_dim);
                    const packed_row = H / 2;
                    const scale_row = H / constants.NVFP4_GROUP_SIZE;
                    quantizeBf16RowsToNvfp4(
                        @ptrCast(@alignCast(ilv_buf)),
                        dst.data.asBytes()[dst_r * packed_row .. (dst_r + batch) * packed_row],
                        dst.scale.asBytes()[dst_r * scale_row .. (dst_r + batch) * scale_row],
                        nvfp4_scale2,
                        batch,
                        H,
                    );
                },
            }
            done += batch;
        }
    }
}

/// Loads column-sharded `o_proj`: `[8192, 8192]` BF16 -> `[8192, 4096]` per rank (BF16 / FP8 / NVFP4).
fn loadOProj(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    dst: *const LinearWeight,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, info.dtype, .BF16, "o_proj must be BF16");

    const rows = constants.HIDDEN_SIZE; // 8192
    const full_cols = constants.Q_DIM; // 8192
    const shard_cols = constants.Q_DIM / 2; // 4096
    const full_row_bytes = full_cols * 2; // 16 KiB
    const shard_row_bytes = shard_cols * 2; // 8 KiB
    const col_byte_off: usize = @as(usize, rank) * shard_row_bytes;

    switch (dst.format) {
        .bf16 => {
            try store.readStrided2D(info, 0, rows, full_row_bytes, col_byte_off, shard_row_bytes, dst.data.asBytes(), scratch);
        },
        .fp8, .nvfp4 => {
            // Split scratch into raw read half + sliced half
            const half = scratch.len / 2;
            const rows_per_chunk = @max(@as(usize, 1), half / full_row_bytes);

            var scale2: f32 = 1.0;
            if (dst.format == .nvfp4) {
                var amax: f32 = 0.0;
                var r: usize = 0;
                while (r < rows) {
                    const batch = @min(rows_per_chunk, rows - r);
                    const sliced = scratch[half .. half + batch * shard_row_bytes];
                    try store.readStrided2D(info, @as(u64, r) * full_row_bytes, batch, full_row_bytes, col_byte_off, shard_row_bytes, sliced, scratch[0..half]);
                    const m = bf16SliceAbsMax(@ptrCast(@alignCast(sliced)));
                    if (m > amax) amax = m;
                    r += batch;
                }
                scale2 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
                dst.scale2.asSlice(f32)[0] = scale2;
            }

            var r: usize = 0;
            while (r < rows) {
                const batch = @min(rows_per_chunk, rows - r);
                const sliced = scratch[half .. half + batch * shard_row_bytes];
                try store.readStrided2D(info, @as(u64, r) * full_row_bytes, batch, full_row_bytes, col_byte_off, shard_row_bytes, sliced, scratch[0..half]);
                const src_u16: []const u16 = @ptrCast(@alignCast(sliced));

                if (dst.format == .fp8) {
                    quantizeBf16RowsToFp8(
                        src_u16,
                        dst.data.asBytes()[r * shard_cols .. (r + batch) * shard_cols],
                        dst.scale.asSlice(f32)[r .. r + batch],
                        batch,
                        shard_cols,
                    );
                } else {
                    const packed_row = shard_cols / 2;
                    const scale_row = shard_cols / constants.NVFP4_GROUP_SIZE;
                    quantizeBf16RowsToNvfp4(
                        src_u16,
                        dst.data.asBytes()[r * packed_row .. (r + batch) * packed_row],
                        dst.scale.asBytes()[r * scale_row .. (r + batch) * scale_row],
                        scale2,
                        batch,
                        shard_cols,
                    );
                }
                r += batch;
            }
        },
    }
}

/// Loads experts `[e_start .. e_end]` of `gate_up_proj` for BF16 expert layers (0 & 61).
fn loadBf16ExpertsGateUp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, info.dtype, .BF16, "L0/L61 gate_up_proj must be BF16");

    const I = constants.MOE_INTERMEDIATE_SIZE / 2; // 2048
    const H = constants.MOE_HIDDEN_SIZE; // 4096
    const row_bytes = H * 2; // 8 KiB
    const expert_full_bytes: u64 = 2 * constants.MOE_INTERMEDIATE_SIZE * row_bytes; // 8192 * 8 KiB = 64 MiB
    const slice_bytes: usize = I * row_bytes; // 2048 * 8 KiB = 16 MiB (fits in WORKER_SCRATCH_BYTES!)
    const gate_rel_off: u64 = @as(u64, rank) * slice_bytes;
    const up_rel_off: u64 = @as(u64, constants.MOE_INTERMEDIATE_SIZE) * row_bytes + @as(u64, rank) * slice_bytes;

    for (e_start..e_end) |e| {
        const base = @as(u64, e) * expert_full_bytes;
        switch (exp.format) {
            .bf16 => {
                if (exp.fused_gate_up) {
                    const dst_off = e * 2 * slice_bytes;
                    try store.readTensorRange(info, base + gate_rel_off, exp.gate_up_data.asBytes()[dst_off .. dst_off + slice_bytes]);
                    try store.readTensorRange(info, base + up_rel_off, exp.gate_up_data.asBytes()[dst_off + slice_bytes .. dst_off + 2 * slice_bytes]);
                } else {
                    const dst_off = e * slice_bytes;
                    try store.readTensorRange(info, base + gate_rel_off, exp.gate_data.asBytes()[dst_off .. dst_off + slice_bytes]);
                    try store.readTensorRange(info, base + up_rel_off, exp.up_data.asBytes()[dst_off .. dst_off + slice_bytes]);
                }
            },
            .fp8 => {
                const g_dst_data = if (exp.fused_gate_up)
                    exp.gate_up_data.asBytes()[(2 * e) * I * H .. (2 * e + 1) * I * H]
                else
                    exp.gate_data.asBytes()[e * I * H .. (e + 1) * I * H];
                const g_dst_scale = if (exp.fused_gate_up)
                    exp.gate_up_scale.asSlice(f32)[(2 * e) * I .. (2 * e + 1) * I]
                else
                    exp.gate_scale.asSlice(f32)[e * I .. (e + 1) * I];
                const u_dst_data = if (exp.fused_gate_up)
                    exp.gate_up_data.asBytes()[(2 * e + 1) * I * H .. (2 * e + 2) * I * H]
                else
                    exp.up_data.asBytes()[e * I * H .. (e + 1) * I * H];
                const u_dst_scale = if (exp.fused_gate_up)
                    exp.gate_up_scale.asSlice(f32)[(2 * e + 1) * I .. (2 * e + 2) * I]
                else
                    exp.up_scale.asSlice(f32)[e * I .. (e + 1) * I];

                // Gate
                try store.readTensorRange(info, base + gate_rel_off, scratch[0..slice_bytes]);
                quantizeBf16RowsToFp8(
                    @ptrCast(@alignCast(scratch[0..slice_bytes])),
                    g_dst_data,
                    g_dst_scale,
                    I,
                    H,
                );
                // Up
                try store.readTensorRange(info, base + up_rel_off, scratch[0..slice_bytes]);
                quantizeBf16RowsToFp8(
                    @ptrCast(@alignCast(scratch[0..slice_bytes])),
                    u_dst_data,
                    u_dst_scale,
                    I,
                    H,
                );
            },
            .nvfp4 => {
                const packed_row = H / 2;
                const scale_cols = H / constants.NVFP4_GROUP_SIZE;
                const packed_exp = I * packed_row;
                const scale_exp = I * scale_cols;
                if (exp.fused_gate_up) {
                    const gu_data = exp.gate_up_data.asBytes();
                    const gu_scale = exp.gate_up_scale.asBytes()[e * 2 * scale_exp .. (e + 1) * 2 * scale_exp];
                    const gu_s2 = exp.gate_up_scale2.asSlice(f32);
                    var row_sc: [scale_cols]u8 = undefined;

                    // Gate -> half 0 + even bytes of uchar2 scale + scale2[2*e]
                    try store.readTensorRange(info, base + gate_rel_off, scratch[0..slice_bytes]);
                    const g_u16: []const u16 = @ptrCast(@alignCast(scratch[0..slice_bytes]));
                    const g_amax = bf16SliceAbsMax(g_u16);
                    const g_s2: f32 = if (g_amax == 0.0) 1.0 else g_amax / (6.0 * 448.0);
                    gu_s2[2 * e] = g_s2;
                    const g_data_dst = gu_data[(2 * e) * packed_exp .. (2 * e + 1) * packed_exp];
                    for (0..I) |r| {
                        quantizeBf16RowsToNvfp4(
                            g_u16[r * H .. (r + 1) * H],
                            g_data_dst[r * packed_row .. (r + 1) * packed_row],
                            &row_sc,
                            g_s2,
                            1,
                            H,
                        );
                        const sc_dst_row = gu_scale[r * 2 * scale_cols .. (r + 1) * 2 * scale_cols];
                        for (0..scale_cols) |g| sc_dst_row[2 * g] = row_sc[g];
                    }

                    // Up -> half 1 + odd bytes of uchar2 scale + scale2[2*e + 1]
                    try store.readTensorRange(info, base + up_rel_off, scratch[0..slice_bytes]);
                    const u_u16: []const u16 = @ptrCast(@alignCast(scratch[0..slice_bytes]));
                    const u_amax = bf16SliceAbsMax(u_u16);
                    const u_s2: f32 = if (u_amax == 0.0) 1.0 else u_amax / (6.0 * 448.0);
                    gu_s2[2 * e + 1] = u_s2;
                    const u_data_dst = gu_data[(2 * e + 1) * packed_exp .. (2 * e + 2) * packed_exp];
                    for (0..I) |r| {
                        quantizeBf16RowsToNvfp4(
                            u_u16[r * H .. (r + 1) * H],
                            u_data_dst[r * packed_row .. (r + 1) * packed_row],
                            &row_sc,
                            u_s2,
                            1,
                            H,
                        );
                        const sc_dst_row = gu_scale[r * 2 * scale_cols .. (r + 1) * 2 * scale_cols];
                        for (0..scale_cols) |g| sc_dst_row[2 * g + 1] = row_sc[g];
                    }
                } else {
                    // Gate
                    try store.readTensorRange(info, base + gate_rel_off, scratch[0..slice_bytes]);
                    const g_u16: []const u16 = @ptrCast(@alignCast(scratch[0..slice_bytes]));
                    const g_amax = bf16SliceAbsMax(g_u16);
                    const g_s2: f32 = if (g_amax == 0.0) 1.0 else g_amax / (6.0 * 448.0);
                    exp.gate_scale2.asSlice(f32)[e] = g_s2;
                    quantizeBf16RowsToNvfp4(
                        g_u16,
                        exp.gate_data.asBytes()[e * packed_exp .. (e + 1) * packed_exp],
                        exp.gate_scale.asBytes()[e * scale_exp .. (e + 1) * scale_exp],
                        g_s2,
                        I,
                        H,
                    );
                    // Up
                    try store.readTensorRange(info, base + up_rel_off, scratch[0..slice_bytes]);
                    const u_u16: []const u16 = @ptrCast(@alignCast(scratch[0..slice_bytes]));
                    const u_amax = bf16SliceAbsMax(u_u16);
                    const u_s2: f32 = if (u_amax == 0.0) 1.0 else u_amax / (6.0 * 448.0);
                    exp.up_scale2.asSlice(f32)[e] = u_s2;
                    quantizeBf16RowsToNvfp4(
                        u_u16,
                        exp.up_data.asBytes()[e * packed_exp .. (e + 1) * packed_exp],
                        exp.up_scale.asBytes()[e * scale_exp .. (e + 1) * scale_exp],
                        u_s2,
                        I,
                        H,
                    );
                }
            },
        }
    }
}

/// Loads experts `[e_start .. e_end]` of `down_proj` for BF16 expert layers (0 & 61).
/// Checkpoint `[256, 4096, 4096]` BF16 -> column-sharded `[256, 4096, 2048]` per rank.
fn loadBf16ExpertsDown(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, info.dtype, .BF16, "L0/L61 down_proj must be BF16");

    const H = constants.MOE_HIDDEN_SIZE; // 4096 output rows
    const full_cols = constants.MOE_INTERMEDIATE_SIZE; // 4096 input cols
    const I = full_cols / 2; // 2048 sharded cols
    const full_row_bytes = full_cols * 2; // 8 KiB
    const shard_row_bytes = I * 2; // 4 KiB
    const col_byte_off: usize = @as(usize, rank) * shard_row_bytes;
    const expert_full_bytes: u64 = @as(u64, H) * full_row_bytes; // 32 MiB
    const expert_shard_bytes: usize = H * shard_row_bytes; // 16 MiB

    // For fp8/nvfp4, keep 8 MiB for strided read scratch and quantize in 1024-row strips (or 2-pass for nvfp4).
    const half_scratch = scratch.len / 2;
    const rows_per_chunk = @max(@as(usize, 1), half_scratch / full_row_bytes);

    for (e_start..e_end) |e| {
        const base = @as(u64, e) * expert_full_bytes;
        switch (exp.format) {
            .bf16 => {
                const dst_off = e * expert_shard_bytes;
                try store.readStrided2D(info, base, H, full_row_bytes, col_byte_off, shard_row_bytes, exp.down_data.asBytes()[dst_off .. dst_off + expert_shard_bytes], scratch);
            },
            .fp8 => {
                var r: usize = 0;
                while (r < H) {
                    const batch = @min(rows_per_chunk, H - r);
                    const sliced = scratch[half_scratch .. half_scratch + batch * shard_row_bytes];
                    try store.readStrided2D(info, base + @as(u64, r) * full_row_bytes, batch, full_row_bytes, col_byte_off, shard_row_bytes, sliced, scratch[0..half_scratch]);
                    const dst_row = e * H + r;
                    quantizeBf16RowsToFp8(
                        @ptrCast(@alignCast(sliced)),
                        exp.down_data.asBytes()[dst_row * I .. (dst_row + batch) * I],
                        exp.down_scale.asSlice(f32)[dst_row .. dst_row + batch],
                        batch,
                        I,
                    );
                    r += batch;
                }
            },
            .nvfp4 => {
                // Pass 1: find expert absmax
                var amax: f32 = 0.0;
                var r: usize = 0;
                while (r < H) {
                    const batch = @min(rows_per_chunk, H - r);
                    const sliced = scratch[half_scratch .. half_scratch + batch * shard_row_bytes];
                    try store.readStrided2D(info, base + @as(u64, r) * full_row_bytes, batch, full_row_bytes, col_byte_off, shard_row_bytes, sliced, scratch[0..half_scratch]);
                    const m = bf16SliceAbsMax(@ptrCast(@alignCast(sliced)));
                    if (m > amax) amax = m;
                    r += batch;
                }
                const s2: f32 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
                exp.down_scale2.asSlice(f32)[e] = s2;

                // Pass 2: quantize
                const packed_row = I / 2;
                const scale_row = I / constants.NVFP4_GROUP_SIZE;
                r = 0;
                while (r < H) {
                    const batch = @min(rows_per_chunk, H - r);
                    const sliced = scratch[half_scratch .. half_scratch + batch * shard_row_bytes];
                    try store.readStrided2D(info, base + @as(u64, r) * full_row_bytes, batch, full_row_bytes, col_byte_off, shard_row_bytes, sliced, scratch[0..half_scratch]);
                    const dst_row = e * H + r;
                    quantizeBf16RowsToNvfp4(
                        @ptrCast(@alignCast(sliced)),
                        exp.down_data.asBytes()[dst_row * packed_row .. (dst_row + batch) * packed_row],
                        exp.down_scale.asBytes()[dst_row * scale_row .. (dst_row + batch) * scale_row],
                        s2,
                        batch,
                        I,
                    );
                    r += batch;
                }
            },
        }
    }
}

/// Loads official NVFP4 experts `[e_start .. e_end]` of `gate_up_proj` + scales for layers 1..60 (UNTOUCHED).
/// Each rank reads ONLY its contiguous 4 MiB gate + 4 MiB up slices per expert via direct `pread`!
fn loadNvfp4ExpertsGateUp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const w_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable);
    const s_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj_weight_scale", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, w_info.dtype, .U8, "L1..60 gate_up_proj must be U8");
    tiger.assertEq(st.DType, s_info.dtype, .F8_E4M3, "L1..60 gate_up_proj_weight_scale must be F8_E4M3");

    const I = constants.MOE_INTERMEDIATE_SIZE / 2; // 2048
    const packed_cols = constants.MOE_HIDDEN_SIZE / 2; // 2048 bytes/row
    const scale_cols = constants.MOE_HIDDEN_SIZE / constants.NVFP4_GROUP_SIZE; // 256 bytes/row

    const w_slice_bytes: usize = I * packed_cols; // 4 MiB per half
    const w_expert_bytes: u64 = 4 * @as(u64, w_slice_bytes); // 16 MiB
    const w_gate_off: u64 = @as(u64, rank) * w_slice_bytes;
    const w_up_off: u64 = 2 * @as(u64, w_slice_bytes) + @as(u64, rank) * w_slice_bytes;

    const s_slice_bytes: usize = I * scale_cols; // 512 KiB per half
    const s_expert_bytes: u64 = 4 * @as(u64, s_slice_bytes); // 2 MiB
    const s_gate_off: u64 = @as(u64, rank) * s_slice_bytes;
    const s_up_off: u64 = 2 * @as(u64, s_slice_bytes) + @as(u64, rank) * s_slice_bytes;

    for (e_start..e_end) |e| {
        const w_base = @as(u64, e) * w_expert_bytes;
        const s_base = @as(u64, e) * s_expert_bytes;
        if (exp.fused_gate_up) {
            const w_dst_off = e * 2 * w_slice_bytes;
            try store.readTensorRange(w_info, w_base + w_gate_off, exp.gate_up_data.asBytes()[w_dst_off .. w_dst_off + w_slice_bytes]);
            try store.readTensorRange(w_info, w_base + w_up_off, exp.gate_up_data.asBytes()[w_dst_off + w_slice_bytes .. w_dst_off + 2 * w_slice_bytes]);

            const g_sc_tmp = scratch[0..s_slice_bytes];
            const u_sc_tmp = scratch[s_slice_bytes .. 2 * s_slice_bytes];
            try store.readTensorRange(s_info, s_base + s_gate_off, g_sc_tmp);
            try store.readTensorRange(s_info, s_base + s_up_off, u_sc_tmp);
            packInterleavedGateUpScales(
                g_sc_tmp,
                u_sc_tmp,
                exp.gate_up_scale.asBytes()[e * 2 * s_slice_bytes .. (e + 1) * 2 * s_slice_bytes],
            );
        } else {
            try store.readTensorRange(w_info, w_base + w_gate_off, exp.gate_data.asBytes()[e * w_slice_bytes .. (e + 1) * w_slice_bytes]);
            try store.readTensorRange(w_info, w_base + w_up_off, exp.up_data.asBytes()[e * w_slice_bytes .. (e + 1) * w_slice_bytes]);

            try store.readTensorRange(s_info, s_base + s_gate_off, exp.gate_scale.asBytes()[e * s_slice_bytes .. (e + 1) * s_slice_bytes]);
            try store.readTensorRange(s_info, s_base + s_up_off, exp.up_scale.asBytes()[e * s_slice_bytes .. (e + 1) * s_slice_bytes]);
        }
    }

    // Load `gate_up_proj_weight_scale_2` [256, 2] F32 once on chunk 0.
    if (e_start == 0) {
        const s2_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj_weight_scale_2", .{layer}) catch unreachable);
        tiger.assertEq(st.DType, s2_info.dtype, .F32, "gate_up_proj_weight_scale_2 must be F32");
        try store.readTensorFull(s2_info, scratch[0..s2_info.nbytes()]);
        const src_f32: []const f32 = @ptrCast(@alignCast(scratch[0..s2_info.nbytes()]));
        if (exp.fused_gate_up) {
            const gu_s2 = exp.gate_up_scale2.asSlice(f32);
            if (s2_info.ndim == 2 and s2_info.shape[1] == 2) {
                @memcpy(gu_s2, src_f32[0 .. constants.NUM_EXPERTS * 2]);
            } else {
                for (0..constants.NUM_EXPERTS) |e| {
                    gu_s2[e * 2] = src_f32[e];
                    gu_s2[e * 2 + 1] = src_f32[e];
                }
            }
        } else {
            const g_s2 = exp.gate_scale2.asSlice(f32);
            const u_s2 = exp.up_scale2.asSlice(f32);
            if (s2_info.ndim == 2 and s2_info.shape[1] == 2) {
                for (0..constants.NUM_EXPERTS) |e| {
                    g_s2[e] = src_f32[e * 2];
                    u_s2[e] = src_f32[e * 2 + 1];
                }
            } else {
                @memcpy(g_s2, src_f32[0..constants.NUM_EXPERTS]);
                @memcpy(u_s2, src_f32[0..constants.NUM_EXPERTS]);
            }
        }
    }
}

/// Loads official NVFP4 experts `[e_start .. e_end]` of `down_proj` + scales for layers 1..60 (UNTOUCHED).
/// Column-sharded along input dim: `U8 [256, 4096, 1024]`, `F8_E4M3 [256, 4096, 128]`, `F32 [256]`.
fn loadNvfp4ExpertsDown(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const w_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable);
    const s_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj_weight_scale", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, w_info.dtype, .U8, "L1..60 down_proj must be U8");
    tiger.assertEq(st.DType, s_info.dtype, .F8_E4M3, "L1..60 down_proj_weight_scale must be F8_E4M3");

    const H = constants.MOE_HIDDEN_SIZE; // 4096 rows
    const w_full_row: usize = constants.MOE_INTERMEDIATE_SIZE / 2; // 2048 bytes
    const w_shard_row: usize = w_full_row / 2; // 1024 bytes
    const w_col_off: usize = @as(usize, rank) * w_shard_row;
    const w_exp_full: u64 = @as(u64, H) * w_full_row; // 8 MiB
    const w_exp_shard: usize = H * w_shard_row; // 4 MiB

    const s_full_row: usize = constants.MOE_INTERMEDIATE_SIZE / constants.NVFP4_GROUP_SIZE; // 256 bytes
    const s_shard_row: usize = s_full_row / 2; // 128 bytes
    const s_col_off: usize = @as(usize, rank) * s_shard_row;
    const s_exp_full: u64 = @as(u64, H) * s_full_row; // 1 MiB
    const s_exp_shard: usize = H * s_shard_row; // 512 KiB

    for (e_start..e_end) |e| {
        try store.readStrided2D(
            w_info,
            @as(u64, e) * w_exp_full,
            H,
            w_full_row,
            w_col_off,
            w_shard_row,
            exp.down_data.asBytes()[e * w_exp_shard .. (e + 1) * w_exp_shard],
            scratch,
        );
        try store.readStrided2D(
            s_info,
            @as(u64, e) * s_exp_full,
            H,
            s_full_row,
            s_col_off,
            s_shard_row,
            exp.down_scale.asBytes()[e * s_exp_shard .. (e + 1) * s_exp_shard],
            scratch,
        );
    }

    if (e_start == 0) {
        const s2_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj_weight_scale_2", .{layer}) catch unreachable);
        tiger.assertEq(st.DType, s2_info.dtype, .F32, "down_proj_weight_scale_2 must be F32");
        try store.readTensorFull(s2_info, exp.down_scale2.asBytes());
    }
}

/// Move 37 Whole-Expert EP=2: Loads full-width (I=4096) local experts `le in [e_start .. e_end)`
/// where `e_global = le * 2 + rank` for BF16 expert layers (0 & 61). Zero strided slicing!
fn loadBf16ExpertsGateUpEp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, info.dtype, .BF16, "L0/L61 gate_up_proj must be BF16");
    tiger.assertAlways(exp.fused_gate_up, "EP-MoE requires --fused-weights");

    const I = constants.MOE_INTERMEDIATE_SIZE; // 4096 full width
    const H = constants.MOE_HIDDEN_SIZE; // 4096
    const row_bytes = H * 2; // 8 KiB
    const half_bytes: usize = I * row_bytes; // 32 MiB (gate or up)
    const expert_full_bytes: u64 = 2 * @as(u64, half_bytes); // 64 MiB

    for (e_start..e_end) |le| {
        const e_glob = le * 2 + @as(usize, rank);
        const base = @as(u64, e_glob) * expert_full_bytes;
        switch (exp.format) {
            .bf16 => {
                // Single contiguous 64 MiB read directly into GPU slab!
                try store.readTensorRange(info, base, exp.gate_up_data.asBytes()[le * (2 * half_bytes) .. (le + 1) * (2 * half_bytes)]);
            },
            .nvfp4 => {
                const packed_row = H / 2;
                const scale_cols = H / constants.NVFP4_GROUP_SIZE;
                const packed_exp = I * packed_row;
                const scale_exp = I * scale_cols;
                const gu_data = exp.gate_up_data.asBytes();
                const gu_scale = exp.gate_up_scale.asBytes()[le * 2 * scale_exp .. (le + 1) * 2 * scale_exp];
                const gu_s2 = exp.gate_up_scale2.asSlice(f32);
                const strip_rows = I / 2; // 2048 rows = 16 MiB = WORKER_SCRATCH_BYTES
                const strip_bytes = strip_rows * row_bytes;
                var row_sc: [scale_cols]u8 = undefined;

                var g_amax: f32 = 0.0;
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const m = bf16SliceAbsMax(@ptrCast(@alignCast(scratch[0..strip_bytes])));
                    if (m > g_amax) g_amax = m;
                }
                const g_s2: f32 = if (g_amax == 0.0) 1.0 else g_amax / (6.0 * 448.0);
                gu_s2[2 * le] = g_s2;
                const g_data_dst = gu_data[(2 * le) * packed_exp .. (2 * le + 1) * packed_exp];
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const u16s: []const u16 = @ptrCast(@alignCast(scratch[0..strip_bytes]));
                    for (0..strip_rows) |rr| {
                        const r = st_i * strip_rows + rr;
                        quantizeBf16RowsToNvfp4(u16s[rr * H .. (rr + 1) * H], g_data_dst[r * packed_row .. (r + 1) * packed_row], &row_sc, g_s2, 1, H);
                        const sc_dst_row = gu_scale[r * 2 * scale_cols .. (r + 1) * 2 * scale_cols];
                        for (0..scale_cols) |g| sc_dst_row[2 * g] = row_sc[g];
                    }
                }
                var u_amax: f32 = 0.0;
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + half_bytes + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const m = bf16SliceAbsMax(@ptrCast(@alignCast(scratch[0..strip_bytes])));
                    if (m > u_amax) u_amax = m;
                }
                const u_s2: f32 = if (u_amax == 0.0) 1.0 else u_amax / (6.0 * 448.0);
                gu_s2[2 * le + 1] = u_s2;
                const u_data_dst = gu_data[(2 * le + 1) * packed_exp .. (2 * le + 2) * packed_exp];
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + half_bytes + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const u16s: []const u16 = @ptrCast(@alignCast(scratch[0..strip_bytes]));
                    for (0..strip_rows) |rr| {
                        const r = st_i * strip_rows + rr;
                        quantizeBf16RowsToNvfp4(u16s[rr * H .. (rr + 1) * H], u_data_dst[r * packed_row .. (r + 1) * packed_row], &row_sc, u_s2, 1, H);
                        const sc_dst_row = gu_scale[r * 2 * scale_cols .. (r + 1) * 2 * scale_cols];
                        for (0..scale_cols) |g| sc_dst_row[2 * g + 1] = row_sc[g];
                    }
                }
            },
            .fp8 => return error.UnsupportedFormat,
        }
    }
}

fn loadBf16ExpertsDownEp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, info.dtype, .BF16, "L0/L61 down_proj must be BF16");

    const H = constants.MOE_HIDDEN_SIZE; // 4096
    const I = constants.MOE_INTERMEDIATE_SIZE; // 4096 full width
    const row_bytes = I * 2; // 8 KiB
    const exp_bytes: usize = H * row_bytes; // 32 MiB

    for (e_start..e_end) |le| {
        const e_glob = le * 2 + @as(usize, rank);
        const base = @as(u64, e_glob) * @as(u64, exp_bytes);
        switch (exp.format) {
            .bf16 => {
                // Single contiguous 32 MiB read directly into GPU slab!
                try store.readTensorRange(info, base, exp.down_data.asBytes()[le * exp_bytes .. (le + 1) * exp_bytes]);
            },
            .nvfp4 => {
                const strip_rows = H / 2; // 2048 rows = 16 MiB
                const strip_bytes = strip_rows * row_bytes;
                const packed_row = I / 2;
                const scale_cols = I / constants.NVFP4_GROUP_SIZE;
                var amax: f32 = 0.0;
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const m = bf16SliceAbsMax(@ptrCast(@alignCast(scratch[0..strip_bytes])));
                    if (m > amax) amax = m;
                }
                const s2: f32 = if (amax == 0.0) 1.0 else amax / (6.0 * 448.0);
                exp.down_scale2.asSlice(f32)[le] = s2;
                const d_dst = exp.down_data.asBytes()[le * H * packed_row .. (le + 1) * H * packed_row];
                const s_dst = exp.down_scale.asBytes()[le * H * scale_cols .. (le + 1) * H * scale_cols];
                for (0..2) |st_i| {
                    try store.readTensorRange(info, base + @as(u64, st_i) * strip_bytes, scratch[0..strip_bytes]);
                    const u16s: []const u16 = @ptrCast(@alignCast(scratch[0..strip_bytes]));
                    quantizeBf16RowsToNvfp4(
                        u16s,
                        d_dst[st_i * strip_rows * packed_row .. (st_i + 1) * strip_rows * packed_row],
                        s_dst[st_i * strip_rows * scale_cols .. (st_i + 1) * strip_rows * scale_cols],
                        s2,
                        strip_rows,
                        I,
                    );
                }
            },
            .fp8 => return error.UnsupportedFormat,
        }
    }
}

fn loadNvfp4ExpertsGateUpEp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const w_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable);
    const s_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj_weight_scale", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, w_info.dtype, .U8, "L1..60 gate_up_proj must be U8");
    tiger.assertEq(st.DType, s_info.dtype, .F8_E4M3, "L1..60 gate_up_proj_weight_scale must be F8_E4M3");
    tiger.assertAlways(exp.fused_gate_up, "EP-MoE requires --fused-weights");

    const I = constants.MOE_INTERMEDIATE_SIZE; // 4096 full width
    const packed_cols = constants.MOE_HIDDEN_SIZE / 2; // 2048 bytes/row
    const scale_cols = constants.MOE_HIDDEN_SIZE / constants.NVFP4_GROUP_SIZE; // 256 bytes/row
    const w_expert_bytes: usize = 2 * I * packed_cols; // 16 MiB contiguous [gate; up]!
    const s_half_bytes: usize = I * scale_cols; // 1 MiB
    const s_expert_bytes: usize = 2 * s_half_bytes; // 2 MiB

    for (e_start..e_end) |le| {
        const e_glob = le * 2 + @as(usize, rank);
        try store.readTensorRange(
            w_info,
            @as(u64, e_glob) * @as(u64, w_expert_bytes),
            exp.gate_up_data.asBytes()[le * w_expert_bytes .. (le + 1) * w_expert_bytes],
        );
        try store.readTensorRange(
            s_info,
            @as(u64, e_glob) * @as(u64, s_expert_bytes),
            scratch[0..s_expert_bytes],
        );
        packInterleavedGateUpScales(
            scratch[0..s_half_bytes],
            scratch[s_half_bytes..s_expert_bytes],
            exp.gate_up_scale.asBytes()[le * s_expert_bytes .. (le + 1) * s_expert_bytes],
        );
    }

    if (e_start == 0) {
        const s2_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj_weight_scale_2", .{layer}) catch unreachable);
        tiger.assertEq(st.DType, s2_info.dtype, .F32, "gate_up_proj_weight_scale_2 must be F32");
        try store.readTensorFull(s2_info, scratch[0..s2_info.nbytes()]);
        const src_f32: []const f32 = @ptrCast(@alignCast(scratch[0..s2_info.nbytes()]));
        const gu_s2 = exp.gate_up_scale2.asSlice(f32);
        const n_loc = constants.NUM_EXPERTS / 2;
        if (s2_info.ndim == 2 and s2_info.shape[1] == 2) {
            for (0..n_loc) |le| {
                const eg = le * 2 + @as(usize, rank);
                gu_s2[le * 2] = src_f32[eg * 2];
                gu_s2[le * 2 + 1] = src_f32[eg * 2 + 1];
            }
        } else {
            for (0..n_loc) |le| {
                const eg = le * 2 + @as(usize, rank);
                gu_s2[le * 2] = src_f32[eg];
                gu_s2[le * 2 + 1] = src_f32[eg];
            }
        }
    }
}

fn loadNvfp4ExpertsDownEp(
    store: *const st.SafetensorsStore,
    layer: usize,
    rank: u32,
    e_start: usize,
    e_end: usize,
    exp: *const ExpertWeights,
    scratch: []u8,
) !void {
    var name_buf: [128]u8 = undefined;
    const w_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable);
    const s_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj_weight_scale", .{layer}) catch unreachable);
    tiger.assertEq(st.DType, w_info.dtype, .U8, "L1..60 down_proj must be U8");
    tiger.assertEq(st.DType, s_info.dtype, .F8_E4M3, "L1..60 down_proj_weight_scale must be F8_E4M3");

    const H = constants.MOE_HIDDEN_SIZE; // 4096 rows
    const w_exp_full: usize = H * (constants.MOE_INTERMEDIATE_SIZE / 2); // 8 MiB contiguous!
    const s_exp_full: usize = H * (constants.MOE_INTERMEDIATE_SIZE / constants.NVFP4_GROUP_SIZE); // 1 MiB contiguous!

    for (e_start..e_end) |le| {
        const e_glob = le * 2 + @as(usize, rank);
        try store.readTensorRange(w_info, @as(u64, e_glob) * @as(u64, w_exp_full), exp.down_data.asBytes()[le * w_exp_full .. (le + 1) * w_exp_full]);
        try store.readTensorRange(s_info, @as(u64, e_glob) * @as(u64, s_exp_full), exp.down_scale.asBytes()[le * s_exp_full .. (le + 1) * s_exp_full]);
    }

    if (e_start == 0) {
        const s2_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj_weight_scale_2", .{layer}) catch unreachable);
        tiger.assertEq(st.DType, s2_info.dtype, .F32, "down_proj_weight_scale_2 must be F32");
        try store.readTensorFull(s2_info, scratch[0..s2_info.nbytes()]);
        const src_f32: []const f32 = @ptrCast(@alignCast(scratch[0..s2_info.nbytes()]));
        const dst_f32 = exp.down_scale2.asSlice(f32);
        const n_loc = constants.NUM_EXPERTS / 2;
        for (0..n_loc) |le| {
            dst_f32[le] = src_f32[le * 2 + @as(usize, rank)];
        }
    }
}

fn loadVisionLayer(store: *const st.SafetensorsStore, vl: usize, dst: *const VisionLayerWeights, scratch: []u8) !void {
    var name_buf: [128]u8 = undefined;
    const VH = constants.VISION_HIDDEN; // 1536
    const head_dim = constants.VISION_HEAD_DIM; // 96
    const row_bytes = VH * 2; // 3072
    const qkv_part_w = VH * row_bytes; // 4.5 MiB (fits in WORKER_SCRATCH_BYTES)
    const qkv_part_b = VH * 2; // 3072 bytes

    // Norms
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.norm1.weight", .{vl}) catch unreachable), dst.norm1_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.norm1.bias", .{vl}) catch unreachable), dst.norm1_bias.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.norm2.weight", .{vl}) catch unreachable), dst.norm2_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.norm2.bias", .{vl}) catch unreachable), dst.norm2_bias.asBytes());

    // Fused qkv_proj.weight [4608, 1536] with Q & K RoPE-interleaved (head_dim=96)
    const qw_dst = dst.qkv_weight.asBytes();
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.q_proj.weight", .{vl}) catch unreachable), scratch[0..qkv_part_w]);
    interleaveRopeRows(scratch[0..qkv_part_w], qw_dst[0..qkv_part_w], VH, row_bytes, head_dim);

    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.k_proj.weight", .{vl}) catch unreachable), scratch[0..qkv_part_w]);
    interleaveRopeRows(scratch[0..qkv_part_w], qw_dst[qkv_part_w .. 2 * qkv_part_w], VH, row_bytes, head_dim);

    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.v_proj.weight", .{vl}) catch unreachable), qw_dst[2 * qkv_part_w .. 3 * qkv_part_w]);

    // Fused qkv_proj.bias [4608] with Q & K RoPE-interleaved (head_dim=96)
    const qb_dst = dst.qkv_bias.asBytes();
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{vl}) catch unreachable), scratch[0..qkv_part_b]);
    interleaveRopeRows(scratch[0..qkv_part_b], qb_dst[0..qkv_part_b], VH, 2, head_dim);

    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{vl}) catch unreachable), scratch[0..qkv_part_b]);
    interleaveRopeRows(scratch[0..qkv_part_b], qb_dst[qkv_part_b .. 2 * qkv_part_b], VH, 2, head_dim);

    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{vl}) catch unreachable), qb_dst[2 * qkv_part_b .. 3 * qkv_part_b]);

    // Output proj + MLP
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.proj.weight", .{vl}) catch unreachable), dst.proj_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.attn.proj.bias", .{vl}) catch unreachable), dst.proj_bias.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.mlp.fc1.weight", .{vl}) catch unreachable), dst.fc1_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{vl}) catch unreachable), dst.fc1_bias.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.mlp.fc2.weight", .{vl}) catch unreachable), dst.fc2_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{vl}) catch unreachable), dst.fc2_bias.asBytes());
}

fn loadVisionGlobals(store: *const st.SafetensorsStore, vw: *const VisionWeights) !void {
    try store.readTensorFull(try store.getRequired("model.vision_tower.patch_embedder.patch_embedding.weight"), vw.patch_embedding.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_tower.patch_embedder.position_embedding_table.weight"), vw.position_embedding_table.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_tower.ln_pre.weight"), vw.ln_pre_weight.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_tower.ln_pre.bias"), vw.ln_pre_bias.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_tower.ln_post.weight"), vw.ln_post_weight.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_tower.ln_post.bias"), vw.ln_post_bias.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_adapter.fc1.weight"), vw.adapter_fc1.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_adapter.fc2.weight"), vw.adapter_fc2.asBytes());
    try store.readTensorFull(try store.getRequired("model.vision_projection.weight"), vw.vision_projection.asBytes());
}

fn loadAudioStage(store: *const st.SafetensorsStore, s: usize, dst: *const AudioStageWeights) !void {
    var name_buf: [128]u8 = undefined;
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.patch_embedder.proj.weight", .{s}) catch unreachable), dst.patch_proj_weight.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.patch_embedder.proj.bias", .{s}) catch unreachable), dst.patch_proj_bias.asBytes());
    try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.patch_embedder.norm.weight", .{s}) catch unreachable), dst.patch_norm_weight.asBytes());

    for (0..2) |cb| {
        const b = &dst.conv_blocks[cb];
        // Checkpoint stores conv.weight as BF16 [channels, 1, 7], which is byte-identical to contiguous [channels, 7]!
        const conv_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.conv.weight", .{ s, cb }) catch unreachable);
        tiger.assertEq(usize, conv_info.nbytes(), b.conv_weight.size, "audio conv.weight contiguous [C, 7] size");
        try store.readTensorFull(conv_info, b.conv_weight.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.conv.bias", .{ s, cb }) catch unreachable), b.conv_bias.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.norm.weight", .{ s, cb }) catch unreachable), b.norm_weight.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc1.weight", .{ s, cb }) catch unreachable), b.fc1_weight.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc1.bias", .{ s, cb }) catch unreachable), b.fc1_bias.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc2.weight", .{ s, cb }) catch unreachable), b.fc2_weight.asBytes());
        try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc2.bias", .{ s, cb }) catch unreachable), b.fc2_bias.asBytes());
    }
}

fn loadAudioGlobals(store: *const st.SafetensorsStore, aw: *const AudioWeights) !void {
    try store.readTensorFull(try store.getRequired("model.audio_tower.norm.weight"), aw.norm_weight.asBytes());
    try store.readTensorFull(try store.getRequired("model.audio_tower.proj.weight"), aw.proj_weight.asBytes());
    try store.readTensorFull(try store.getRequired("model.audio_tower.proj.bias"), aw.proj_bias.asBytes());
    try store.readTensorFull(try store.getRequired("model.audio_tower.post_proj_norm.weight"), aw.post_proj_norm_weight.asBytes());
}

// ============================================================================
// Multi-Threaded Work Queue Loader
// ============================================================================

const LoadJobKind = enum(u8) {
    embed_chunk,
    final_norm,
    lm_head_chunk,
    layer_dense,
    experts_gate_up,
    experts_down,
    vision_globals,
    vision_layer,
    audio_stage,
    audio_globals,
};

const LoadJob = struct {
    kind: LoadJobKind,
    index: u32 = 0, // layer_idx, stage_idx, or chunk_idx
    start: u32 = 0, // start row or start expert
    end: u32 = 0, // end row or end expert
};

const WorkerShared = struct {
    store: *const st.SafetensorsStore,
    weights: *ModelWeights,
    opts: LoadOptions,
    jobs: []const LoadJob,
    next_job: std.atomic.Value(usize),
    done_jobs: std.atomic.Value(usize),
    last_reported_pct: std.atomic.Value(usize),
    has_error: std.atomic.Value(bool),
    t0_ns: u64,
};

fn executeJob(shared: *const WorkerShared, job: LoadJob, scratch: []u8) !void {
    const store = shared.store;
    const weights = shared.weights;
    const opts = shared.opts;

    switch (job.kind) {
        .embed_chunk => {
            const info = try store.getRequired("model.language_model.embed_tokens.weight");
            const row_bytes = constants.HIDDEN_SIZE * 2;
            const start: usize = job.start;
            const count: usize = job.end - job.start;
            try store.readRows(info, start, count, weights.embed_tokens.asBytes()[start * row_bytes .. (start + count) * row_bytes]);
        },
        .final_norm => {
            const info = try store.getRequired("model.language_model.norm.weight");
            tiger.assertEq(st.DType, info.dtype, .BF16, "final_norm must be BF16");
            try store.readTensorFull(info, weights.final_norm.asBytes());
        },
        .lm_head_chunk => {
            const info = try store.getRequired("lm_head.weight");
            const rank_base: usize = @as(usize, opts.rank) * (constants.VOCAB_SIZE / 2);
            const start: usize = job.start;
            const count: usize = job.end - job.start;
            try loadRowSlicedLinear(store, info, rank_base + start, count, &weights.lm_head, start, null, scratch);
        },
        .layer_dense => {
            const l: usize = job.index;
            const lw = &weights.layers[l];
            var name_buf: [128]u8 = undefined;

            // 5 zero-centered norms (+1.0 in FP32 -> BF16)
            try loadZeroCenteredNorm(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.input_layernorm.weight", .{l}) catch unreachable, lw.input_layernorm, scratch);
            try loadZeroCenteredNorm(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{l}) catch unreachable, lw.pre_feedforward_layernorm, scratch);
            try loadZeroCenteredNorm(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{l}) catch unreachable, lw.post_feedforward_layernorm, scratch);
            try loadZeroCenteredNorm(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.pre_expert_norm.weight", .{l}) catch unreachable, lw.pre_expert_norm, scratch);
            try loadZeroCenteredNorm(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.post_expert_norm.weight", .{l}) catch unreachable, lw.post_expert_norm, scratch);

            // Residual gates -> FP32 alpha/beta
            try loadResidualGate(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.post_attention_residual_gate.gate", .{l}) catch unreachable, lw.add_attn_alpha, lw.add_attn_beta, scratch);
            try loadResidualGate(store, std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.post_feedforward_residual_gate.gate", .{l}) catch unreachable, lw.add_ffn_alpha, lw.add_ffn_beta, scratch);

            // Attention QKVG + O
            try loadQkvgProj(store, l, opts.rank, &lw.qkvg_proj, scratch);
            try loadOProj(store, l, opts.rank, &lw.o_proj, scratch);

            // MoE router
            try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) catch unreachable), lw.router_weight.asBytes());
            try store.readTensorFull(try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}) catch unreachable), lw.router_bias.asBytes());

            // Pre/post expert compression projections
            const pre_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.pre_expert_proj.weight", .{l}) catch unreachable);
            const pre_start: usize = if (opts.shard_expert_projs) @as(usize, opts.rank) * (constants.MOE_HIDDEN_SIZE / 2) else 0;
            try loadRowSlicedLinear(store, pre_info, pre_start, lw.pre_expert_proj.rows, &lw.pre_expert_proj, 0, null, scratch);

            const post_info = try store.getRequired(std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.post_expert_proj.weight", .{l}) catch unreachable);
            const post_start: usize = if (opts.shard_expert_projs) @as(usize, opts.rank) * (constants.HIDDEN_SIZE / 2) else 0;
            try loadRowSlicedLinear(store, post_info, post_start, lw.post_expert_proj.rows, &lw.post_expert_proj, 0, null, scratch);
        },
        .experts_gate_up => {
            const l: usize = job.index;
            const lw = &weights.layers[l];
            if (opts.ep_moe) {
                if (lw.is_bf16_expert_layer) {
                    try loadBf16ExpertsGateUpEp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
                } else {
                    try loadNvfp4ExpertsGateUpEp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
                }
            } else if (lw.is_bf16_expert_layer) {
                try loadBf16ExpertsGateUp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
            } else {
                try loadNvfp4ExpertsGateUp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
            }
        },
        .experts_down => {
            const l: usize = job.index;
            const lw = &weights.layers[l];
            if (opts.ep_moe) {
                if (lw.is_bf16_expert_layer) {
                    try loadBf16ExpertsDownEp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
                } else {
                    try loadNvfp4ExpertsDownEp(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
                }
            } else if (lw.is_bf16_expert_layer) {
                try loadBf16ExpertsDown(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
            } else {
                try loadNvfp4ExpertsDown(store, l, opts.rank, job.start, job.end, &lw.experts, scratch);
            }
        },
        .vision_globals => {
            try loadVisionGlobals(store, &weights.vision.?);
        },
        .vision_layer => {
            try loadVisionLayer(store, job.index, &weights.vision.?.layers[job.index], scratch);
        },
        .audio_stage => {
            try loadAudioStage(store, job.index, &weights.audio.?.stages[job.index]);
        },
        .audio_globals => {
            try loadAudioGlobals(store, &weights.audio.?);
        },
    }
}

fn workerMain(shared: *WorkerShared, out_err: *?anyerror) void {
    const allocator = std.heap.c_allocator;
    const scratch = allocator.alignedAlloc(u8, .@"64", WORKER_SCRATCH_BYTES) catch |e| {
        out_err.* = e;
        shared.has_error.store(true, .release);
        return;
    };
    defer allocator.free(scratch);

    // Dedicated 16 KiB page-aligned 4 MiB CPU bounce buffer so F_NOCACHE pread
    // never DMAs directly onto IOGPU/Metal backing pages.
    const io_bounce = allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(16384), 4 * 1024 * 1024) catch |e| {
        out_err.* = e;
        shared.has_error.store(true, .release);
        return;
    };
    st.setThreadBounceBuf(io_bounce);
    defer {
        st.setThreadBounceBuf(null);
        allocator.free(io_bounce);
    }

    const total = shared.jobs.len;
    while (!shared.has_error.load(.acquire)) {
        const idx = shared.next_job.fetchAdd(1, .monotonic);
        if (idx >= total) break;

        executeJob(shared, shared.jobs[idx], scratch) catch |e| {
            out_err.* = e;
            shared.has_error.store(true, .release);
            return;
        };

        const done = shared.done_jobs.fetchAdd(1, .monotonic) + 1;
        if (shared.opts.verbose and total >= 10) {
            const pct = (done * 100) / total;
            const bucket = (pct / 20) * 20;
            if (bucket >= 20) {
                const prev = shared.last_reported_pct.load(.monotonic);
                if (bucket > prev) {
                    if (shared.last_reported_pct.cmpxchgStrong(prev, bucket, .acq_rel, .monotonic) == null) {
                        const sec = @as(f64, @floatFromInt(nowNs() - shared.t0_ns)) / 1e9;
                        std.debug.print("[weights] rank={d} progress {d}% ({d}/{d} jobs, {d:.2}s)\n", .{
                            shared.opts.rank, bucket, done, total, sec,
                        });
                    }
                }
            }
        }
    }
}

/// Loads `Muse-Spark-Open-816B-A42B-NVFP4` weights directly from safetensors shards
/// into unified-memory Metal slabs via lock-free multi-threaded `pread`.
pub fn load(
    allocator: std.mem.Allocator,
    ctx: *metal.Context,
    model_dir: []const u8,
    opts: LoadOptions,
) !ModelWeights {
    const t0 = nowNs();
    const report = planBudget(opts);

    if (opts.verbose) {
        std.debug.print(
            "[weights] Opening '{s}' | rank={d}/{d} mode={s} layers={d}/{d} multimodal={} | slabs={d} ({d:.2} GiB)\n",
            .{
                model_dir,
                opts.rank,
                opts.world_size,
                @tagName(opts.precision),
                report.num_layers,
                constants.NUM_LAYERS,
                opts.rank == 0 and opts.load_multimodal,
                report.plan.num_slabs,
                @as(f64, @floatFromInt(report.total_slab_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
    }

    var store = try st.SafetensorsStore.openDir(allocator, model_dir);
    defer store.deinit();

    var arena = try GpuArena.initFromPlan(ctx, &report.plan);
    errdefer arena.deinit(ctx);
    // Commit & wire residency BEFORE populating 255 GiB of slabs so macOS XNU evicts
    // clean file-cache pages instead of compressing unwired anonymous weight pages!
    try arena.commit(ctx);
    // Phase 11 Lever P11-L2: GPU-striped first-touch across all 16 KiB pages so XNU/IOGPU
    // interleaves physical pages across both M5 Ultra dies before CPU pread touches them.
    if (opts.first_touch_fn) |ft_fn| {
        try ft_fn(opts.first_touch_ctx, ctx, &arena);
    }

    var weights = ModelWeights{
        .arena = arena,
        .rank = opts.rank,
        .world_size = opts.world_size,
        .precision = opts.precision,
        .shard_expert_projs = opts.shard_expert_projs,
        .fused_moe_gate_up = opts.fused_moe_gate_up,
        .ep_moe = opts.ep_moe,
        .num_loaded_layers = report.num_layers,
    };

    // Deterministic single-threaded bump allocation (zero locking during I/O!)
    allocateWeightsLayout(&weights, opts);
    tiger.assertEq(usize, weights.arena.total_used, report.payload_bytes, "ModelWeights arena allocation matches plan");

    // Build parallel job list
    var jobs: std.ArrayList(LoadJob) = .empty;
    defer jobs.deinit(allocator);

    if (opts.load_embed_tokens) {
        const chunks: usize = 8;
        const rows_per = constants.VOCAB_SIZE / chunks;
        for (0..chunks) |c| {
            const s = c * rows_per;
            const e = if (c + 1 == chunks) constants.VOCAB_SIZE else (c + 1) * rows_per;
            try jobs.append(allocator, .{ .kind = .embed_chunk, .start = @intCast(s), .end = @intCast(e) });
        }
    }

    try jobs.append(allocator, .{ .kind = .final_norm });

    {
        const lm_rows = constants.VOCAB_SIZE / 2;
        if (weights.lm_head.format == .nvfp4) {
            // Single job for NVFP4 so global scale2 covers all 101024 rows of lm_head cleanly
            try jobs.append(allocator, .{ .kind = .lm_head_chunk, .start = 0, .end = @intCast(lm_rows) });
        } else {
            const chunks: usize = 8;
            const rows_per = lm_rows / chunks;
            for (0..chunks) |c| {
                const s = c * rows_per;
                const e = if (c + 1 == chunks) lm_rows else (c + 1) * rows_per;
                try jobs.append(allocator, .{ .kind = .lm_head_chunk, .start = @intCast(s), .end = @intCast(e) });
            }
        }
    }

    // Split experts into 8 parallel chunks/proj/layer across all 16 threads!
    const total_local_exp: usize = if (opts.ep_moe) constants.NUM_EXPERTS / 2 else constants.NUM_EXPERTS;
    const exp_chunk: usize = if (opts.ep_moe) 16 else 32;
    for (0..report.num_layers) |l| {
        try jobs.append(allocator, .{ .kind = .layer_dense, .index = @intCast(l) });
        var e: usize = 0;
        while (e < total_local_exp) : (e += exp_chunk) {
            const e_end = @min(e + exp_chunk, total_local_exp);
            try jobs.append(allocator, .{ .kind = .experts_gate_up, .index = @intCast(l), .start = @intCast(e), .end = @intCast(e_end) });
            try jobs.append(allocator, .{ .kind = .experts_down, .index = @intCast(l), .start = @intCast(e), .end = @intCast(e_end) });
        }
    }

    if (opts.rank == 0 and opts.load_multimodal) {
        try jobs.append(allocator, .{ .kind = .vision_globals });
        for (0..constants.VISION_LAYERS) |vl| {
            try jobs.append(allocator, .{ .kind = .vision_layer, .index = @intCast(vl) });
        }
        for (0..constants.AUDIO_STAGES) |as| {
            try jobs.append(allocator, .{ .kind = .audio_stage, .index = @intCast(as) });
        }
        try jobs.append(allocator, .{ .kind = .audio_globals });
    }

    const n_threads = @max(@as(usize, 1), @min(@min(opts.num_threads, 64), jobs.items.len));
    var shared = WorkerShared{
        .store = &store,
        .weights = &weights,
        .opts = opts,
        .jobs = jobs.items,
        .next_job = std.atomic.Value(usize).init(0),
        .done_jobs = std.atomic.Value(usize).init(0),
        .last_reported_pct = std.atomic.Value(usize).init(0),
        .has_error = std.atomic.Value(bool).init(false),
        .t0_ns = t0,
    };

    var worker_errs: [64]?anyerror = @splat(null);
    if (n_threads == 1) {
        workerMain(&shared, &worker_errs[0]);
    } else {
        var threads: [64]std.Thread = undefined;
        var spawned: usize = 0;
        errdefer {
            shared.has_error.store(true, .release);
            for (0..spawned) |ti| threads[ti].join();
        }
        for (0..n_threads) |ti| {
            threads[ti] = try std.Thread.spawn(.{}, workerMain, .{ &shared, &worker_errs[ti] });
            spawned += 1;
        }
        for (0..spawned) |ti| {
            threads[ti].join();
        }
    }

    for (0..n_threads) |ti| {
        if (worker_errs[ti]) |err| return err;
    }

    try weights.arena.commit(ctx);

    if (opts.verbose) {
        const dt_sec = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const gib = @as(f64, @floatFromInt(report.payload_bytes)) / (1024.0 * 1024.0 * 1024.0);
        std.debug.print(
            "[weights] rank={d} loaded {d:.2} GiB in {d:.2}s ({d:.2} GiB/s) | residency committed\n",
            .{ opts.rank, gib, dt_sec, gib / @max(dt_sec, 1e-6) },
        );
    }

    return weights;
}

// ============================================================================
// Unit Tests (pure CPU math + budget checks)
// ============================================================================

test "normGainBf16 and residualGateCoefficients match sanitize.py / language.py" {
    // 0.0 -> 1.0 (0x3F80)
    try std.testing.expectEqual(@as(u16, 0x3F80), normGainBf16(0x0000));
    // -1.0 (0xBF80) -> 0.0 (0x0000)
    try std.testing.expectEqual(@as(u16, 0x0000), normGainBf16(0xBF80));
    // +0.5 (0x3F00) -> 1.5 (0x3FC0)
    try std.testing.expectEqual(@as(u16, 0x3FC0), normGainBf16(0x3F00));

    // Residual gate at 0.0: beta = 0.5, alpha = sqrt(0.5 * 1.5) = sqrt(0.75)
    const c0 = residualGateCoefficients(0x0000);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), c0.beta, 1e-6);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 0.75)), c0.alpha, 1e-6);
}

test "FP8 E4M3FN and FP4 E2M1 round-trip exactness" {
    // Every finite FP8 E4M3FN code must round-trip identically through fp8E4M3ToF32 -> f32ToFp8E4M3
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if ((b & 0x7F) == 0x7F) continue; // skip NaN
        const f = fp8E4M3ToF32(b);
        const back = f32ToFp8E4M3(f);
        if ((b & 0x7F) == 0) {
            try std.testing.expectEqual(@as(u8, 0), back & 0x7F);
        } else {
            try std.testing.expectEqual(b, back);
        }
    }
    try std.testing.expectEqual(@as(f32, 1.0), fp8E4M3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, 448.0), fp8E4M3ToF32(0x7E));
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToFp8E4M3(1000.0));

    // FP4 E2M1 round-trip
    for (0..16) |q| {
        if (q == 8) continue; // -0.0 maps to 0
        const f = FP4_E2M1_LUT[q];
        try std.testing.expectEqual(@as(u4, @intCast(q)), f32ToFp4E2M1(f));
    }
}

test "interleaveRopeRows matches sanitize.py" {
    // 2 heads, head_dim = 4, 1 u16 per row:
    // head 0: [0, 1, 2, 3] -> [0, 2, 1, 3]
    // head 1: [4, 5, 6, 7] -> [4, 6, 5, 7]
    const src = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var dst: [8]u16 = undefined;
    interleaveRopeRows(std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst), 8, 2, 4);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2, 1, 3, 4, 6, 5, 7 }, &dst);
}

test "planBudget exact/fp8/nvfp4 slab counts fit within 480 GiB M5 Ultra working set" {
    // Default 16 GiB fine-grained IOGPU slabs
    const r0_exact = planBudget(.{ .rank = 0, .precision = .exact, .load_multimodal = true });
    const r1_exact = planBudget(.{ .rank = 1, .precision = .exact, .load_multimodal = true });
    const r0_fp8 = planBudget(.{ .rank = 0, .precision = .fp8, .load_multimodal = true });
    const r0_nvfp4 = planBudget(.{ .rank = 0, .precision = .nvfp4, .load_multimodal = true });

    try std.testing.expect(r0_exact.plan.num_slabs >= 16 and r0_exact.plan.num_slabs <= 19);
    try std.testing.expect(r1_exact.plan.num_slabs >= 15 and r1_exact.plan.num_slabs <= 18);
    try std.testing.expect(r0_fp8.plan.num_slabs <= r0_exact.plan.num_slabs);
    try std.testing.expect(r0_nvfp4.plan.num_slabs <= r0_fp8.plan.num_slabs);
    try std.testing.expect(r0_exact.total_slab_bytes < 270 * 1024 * 1024 * 1024);
    try std.testing.expect(r0_fp8.total_slab_bytes < r0_exact.total_slab_bytes);
    try std.testing.expect(r0_nvfp4.total_slab_bytes < r0_fp8.total_slab_bytes);

    // Explicit large-slab override sanity check
    const r0_big = planBudget(.{ .rank = 0, .precision = .exact, .load_multimodal = true, .max_slab_bytes = 240 * 1024 * 1024 * 1024 });
    try std.testing.expectEqual(@as(usize, 2), r0_big.plan.num_slabs);
}

test "P7-L3 fused expert gate_up budget equality (0 B extra RAM) and bit-exact packing" {
    // 1. Exact byte budget equality between split and fused ExpertWeights across all 3 formats
    for ([_]WeightFormat{ .bf16, .fp8, .nvfp4 }) |fmt| {
        var split_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        var fused_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        ExpertWeights.reserveEx(&split_plan, fmt, false);
        ExpertWeights.reserveEx(&fused_plan, fmt, true);

        try std.testing.expectEqual(ExpertWeights.payloadBytes(fmt), split_plan.payload_bytes);
        try std.testing.expectEqual(split_plan.payload_bytes, fused_plan.payload_bytes);
        try std.testing.expectEqual(split_plan.totalSlabBytes(), fused_plan.totalSlabBytes());
    }

    // 2. Full-model planBudget payload equality across all precision modes (0 B extra RAM)
    for ([_]constants.PrecisionMode{ .exact, .fp8, .nvfp4 }) |prec| {
        const split_rep = planBudget(.{ .rank = 0, .precision = prec, .load_multimodal = true, .fused_moe_gate_up = false });
        const fused_rep = planBudget(.{ .rank = 0, .precision = prec, .load_multimodal = true, .fused_moe_gate_up = true });
        try std.testing.expectEqual(split_rep.payload_bytes, fused_rep.payload_bytes);
        try std.testing.expectEqual(split_rep.expert_bf16_layers_bytes, fused_rep.expert_bf16_layers_bytes);
        try std.testing.expectEqual(split_rep.expert_nvfp4_layers_bytes, fused_rep.expert_nvfp4_layers_bytes);
    }

    // 3. Bit-exact packing/unpacking of gate_up_data, interleaved uchar2 gate_up_scale, and float2 gate_up_scale2
    const E: usize = 3;
    const I: usize = 4;
    const H: usize = 64; // 4 NVFP4 groups of 16
    const packed_row = H / 2;
    const scale_cols = H / constants.NVFP4_GROUP_SIZE;
    const packed_exp = I * packed_row;
    const scale_exp = I * scale_cols;

    var state: u64 = 0xCAFEBABE_12345678;
    var gate_bf16: [E * I * H]u16 = undefined;
    var up_bf16: [E * I * H]u16 = undefined;
    for (0..E * I * H) |idx| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const g_val = (@as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0 - 0.5) * 4.0;
        gate_bf16[idx] = f32ToBf16(g_val);
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const u_val = (@as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0 - 0.5) * 4.0;
        up_bf16[idx] = f32ToBf16(u_val);
    }

    // Reference split NVFP4 quantization
    var split_g_data: [E * packed_exp]u8 = undefined;
    var split_u_data: [E * packed_exp]u8 = undefined;
    var split_g_sc: [E * scale_exp]u8 = undefined;
    var split_u_sc: [E * scale_exp]u8 = undefined;
    var split_g_s2: [E]f32 = undefined;
    var split_u_s2: [E]f32 = undefined;

    for (0..E) |e| {
        const g_slice = gate_bf16[e * I * H .. (e + 1) * I * H];
        const u_slice = up_bf16[e * I * H .. (e + 1) * I * H];
        const g_amax = bf16SliceAbsMax(g_slice);
        const u_amax = bf16SliceAbsMax(u_slice);
        split_g_s2[e] = if (g_amax == 0.0) 1.0 else g_amax / (6.0 * 448.0);
        split_u_s2[e] = if (u_amax == 0.0) 1.0 else u_amax / (6.0 * 448.0);
        quantizeBf16RowsToNvfp4(g_slice, split_g_data[e * packed_exp .. (e + 1) * packed_exp], split_g_sc[e * scale_exp .. (e + 1) * scale_exp], split_g_s2[e], I, H);
        quantizeBf16RowsToNvfp4(u_slice, split_u_data[e * packed_exp .. (e + 1) * packed_exp], split_u_sc[e * scale_exp .. (e + 1) * scale_exp], split_u_s2[e], I, H);
    }

    // Fused packing via row-by-row quantization (matching loadBf16ExpertsGateUp fused NVFP4 path)
    var fused_data: [E * 2 * packed_exp]u8 = undefined;
    var fused_sc: [E * 2 * scale_exp]u8 = undefined;
    var fused_s2: [E * 2]f32 = undefined;
    var row_sc: [scale_cols]u8 = undefined;

    for (0..E) |e| {
        const g_slice = gate_bf16[e * I * H .. (e + 1) * I * H];
        const u_slice = up_bf16[e * I * H .. (e + 1) * I * H];
        const g_s2 = split_g_s2[e];
        const u_s2 = split_u_s2[e];
        fused_s2[2 * e] = g_s2;
        fused_s2[2 * e + 1] = u_s2;

        const g_dst = fused_data[(2 * e) * packed_exp .. (2 * e + 1) * packed_exp];
        const u_dst = fused_data[(2 * e + 1) * packed_exp .. (2 * e + 2) * packed_exp];
        const sc_exp_dst = fused_sc[e * 2 * scale_exp .. (e + 1) * 2 * scale_exp];

        for (0..I) |r| {
            quantizeBf16RowsToNvfp4(g_slice[r * H .. (r + 1) * H], g_dst[r * packed_row .. (r + 1) * packed_row], &row_sc, g_s2, 1, H);
            for (0..scale_cols) |g| sc_exp_dst[r * 2 * scale_cols + 2 * g] = row_sc[g];

            quantizeBf16RowsToNvfp4(u_slice[r * H .. (r + 1) * H], u_dst[r * packed_row .. (r + 1) * packed_row], &row_sc, u_s2, 1, H);
            for (0..scale_cols) |g| sc_exp_dst[r * 2 * scale_cols + 2 * g + 1] = row_sc[g];
        }
    }

    // Verify bit-exact parity against packInterleavedGateUpScales and split arrays
    var packed_via_helper: [E * 2 * scale_exp]u8 = undefined;
    for (0..E) |e| {
        packInterleavedGateUpScales(
            split_g_sc[e * scale_exp .. (e + 1) * scale_exp],
            split_u_sc[e * scale_exp .. (e + 1) * scale_exp],
            packed_via_helper[e * 2 * scale_exp .. (e + 1) * 2 * scale_exp],
        );

        // Co-located gate_up_data: [e, 0, :, :] == gate, [e, 1, :, :] == up
        try std.testing.expectEqualSlices(u8, split_g_data[e * packed_exp .. (e + 1) * packed_exp], fused_data[(2 * e) * packed_exp .. (2 * e + 1) * packed_exp]);
        try std.testing.expectEqualSlices(u8, split_u_data[e * packed_exp .. (e + 1) * packed_exp], fused_data[(2 * e + 1) * packed_exp .. (2 * e + 2) * packed_exp]);

        // Interleaved uchar2 gate_up_scale: [e, row, g, 0] == gate_sc, [e, row, g, 1] == up_sc
        const exp_sc = fused_sc[e * 2 * scale_exp .. (e + 1) * 2 * scale_exp];
        try std.testing.expectEqualSlices(u8, packed_via_helper[e * 2 * scale_exp .. (e + 1) * 2 * scale_exp], exp_sc);
        for (0..I) |r| {
            for (0..scale_cols) |g| {
                const flat = r * scale_cols + g;
                try std.testing.expectEqual(split_g_sc[e * scale_exp + flat], exp_sc[2 * flat]);
                try std.testing.expectEqual(split_u_sc[e * scale_exp + flat], exp_sc[2 * flat + 1]);
            }
        }

        // Packed float2 gate_up_scale2: [e, 0] == gate_s2, [e, 1] == up_s2
        try std.testing.expectEqual(@as(u32, @bitCast(split_g_s2[e])), @as(u32, @bitCast(fused_s2[2 * e])));
        try std.testing.expectEqual(@as(u32, @bitCast(split_u_s2[e])), @as(u32, @bitCast(fused_s2[2 * e + 1])));
    }
}
