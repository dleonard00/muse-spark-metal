const std = @import("std");
pub const constants = @import("constants.zig");
pub const metal = @import("metal.zig");
const tiger = @import("tiger.zig");

// =============================================================================
// C FFI to native/media_macos.m (Zig 0.17.1: extern "c" directly, no @cImport)
// =============================================================================

pub extern "c" fn media_decode_image_rgb(
    src: [*:0]const u8,
    out_rgb_u8: *?[*]u8,
    out_w: *i32,
    out_h: *i32,
) i32;

pub extern "c" fn media_resize_lanczos_rgb(
    src_rgb: [*]const u8,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    dst_rgb: [*]u8,
) i32;

pub extern "c" fn media_decode_video_frames(
    src: [*:0]const u8,
    target_fps: f64,
    max_frames: i32,
    out_frames_rgb: *?[*]u8,
    out_num_frames: *i32,
    out_w: *i32,
    out_h: *i32,
    out_timestamps_f64: *?[*]f64,
) i32;

pub extern "c" fn media_decode_audio_24k_mono(
    src: [*:0]const u8,
    out_pcm_f32: *?[*]f32,
    out_num_samples: *usize,
) i32;

pub extern "c" fn media_free(ptr: ?*anyopaque) void;

// =============================================================================
// Exact port of image_processing.py:_find_resize_target
// =============================================================================

pub const ResizeTarget = struct {
    target_h: usize,
    target_w: usize,
    token_rows: usize,
    token_cols: usize,
    num_tokens: usize,
};

const GridHW = struct { h: usize, w: usize };

fn leastDistortionFit(
    i_nph: f64,
    i_npw: f64,
    img_h: usize,
    img_w: usize,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) ?GridHW {
    const rows = [2]i64{ @intFromFloat(@floor(i_nph)), @intFromFloat(@ceil(i_nph)) };
    const cols = [2]i64{ @intFromFloat(@floor(i_npw)), @intFromFloat(@ceil(i_npw)) };
    const orig_aspect = @as(f64, @floatFromInt(img_h)) / @as(f64, @floatFromInt(img_w));

    var found = false;
    var best_h: usize = 0;
    var best_w: usize = 0;
    var best_dist: f64 = std.math.inf(f64);

    for (rows) |r_i| {
        for (cols) |c_i| {
            if (r_i <= 0 or c_i <= 0) continue;
            const h: usize = @intCast(r_i);
            const w: usize = @intCast(c_i);
            const prod = h * w;
            if (prod < min_tokens or prod > max_tokens) continue;
            const cand_aspect = (@as(f64, @floatFromInt(h * patch_h))) / (@as(f64, @floatFromInt(w * patch_w)));
            const dist = @abs(cand_aspect - orig_aspect);
            if (!found or dist < best_dist) {
                found = true;
                best_dist = dist;
                best_h = h;
                best_w = w;
            }
        }
    }
    if (!found) return null;
    return .{ .h = best_h, .w = best_w };
}

fn leastDistanceFit(
    i_nph: f64,
    i_npw: f64,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) !GridHW {
    var found = false;
    var best_h: usize = 1;
    var best_w: usize = 1;
    var best_l2: f64 = std.math.inf(f64);

    const ph_f: f64 = @floatFromInt(patch_h);
    const pw_f: f64 = @floatFromInt(patch_w);

    for (1..max_tokens + 1) |nph| {
        const npw_upper = max_tokens / nph;
        const npw_lower = (min_tokens + nph - 1) / nph;
        if (npw_upper < npw_lower) continue;

        const lo_f: f64 = @floatFromInt(npw_lower);
        const hi_f: f64 = @floatFromInt(npw_upper);
        const npw_f = std.math.clamp(i_npw, lo_f, hi_f);

        const dh = (@as(f64, @floatFromInt(nph)) - i_nph) * ph_f;
        const dw = (npw_f - i_npw) * pw_f;
        const l2 = dh * dh + dw * dw;
        if (!found or l2 < best_l2) {
            found = true;
            best_l2 = l2;
            best_h = nph;
            best_w = @intFromFloat(npw_f);
        }
    }
    if (!found) return error.InvalidResizeBounds;
    return .{ .h = best_h, .w = best_w };
}

pub fn findResizeTarget(
    img_h: usize,
    img_w: usize,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) !ResizeTarget {
    tiger.assertAlways(img_h > 0 and img_w > 0, "findResizeTarget non-zero image dimensions");
    tiger.assertAlways(patch_h > 0 and patch_w > 0, "findResizeTarget non-zero patch dimensions");

    var i_nph = @as(f64, @floatFromInt(img_h)) / @as(f64, @floatFromInt(patch_h));
    var i_npw = @as(f64, @floatFromInt(img_w)) / @as(f64, @floatFromInt(patch_w));
    const ratio = i_npw / i_nph;

    const max_f: f64 = @floatFromInt(max_tokens);
    const min_f: f64 = @floatFromInt(min_tokens);
    if (i_nph * i_npw > max_f) {
        i_nph = @sqrt(max_f / ratio);
        i_npw = i_nph * ratio;
    } else if (i_nph * i_npw < min_f) {
        i_nph = @sqrt(min_f / ratio);
        i_npw = i_nph * ratio;
    }

    const grid = leastDistortionFit(i_nph, i_npw, img_h, img_w, patch_h, patch_w, min_tokens, max_tokens) orelse
        try leastDistanceFit(i_nph, i_npw, patch_h, patch_w, min_tokens, max_tokens);

    return .{
        .target_h = grid.h * patch_h,
        .target_w = grid.w * patch_w,
        .token_rows = grid.h,
        .token_cols = grid.w,
        .num_tokens = grid.h * grid.w,
    };
}

/// Exact port of video_processing.py:MuseSparkVideoProcessor.sample_frames
pub fn sampleVideoFrameIndices(
    allocator: std.mem.Allocator,
    total_frames: usize,
    source_fps: f64,
    target_fps: f64,
    max_frames: usize,
) ![]usize {
    if (total_frames == 0 or max_frames == 0 or !std.math.isFinite(target_fps) or target_fps <= 0.0 or
        !std.math.isFinite(source_fps) or source_fps <= 0.0)
    {
        return error.InvalidVideoSamplingParams;
    }
    const raw_f = @as(f64, @floatFromInt(total_frames)) * target_fps / source_fps;
    var count: usize = @min(@as(usize, @intFromFloat(@max(0.0, raw_f))), @min(max_frames, total_frames));
    const tp = constants.VISION_TEMPORAL_PATCH;
    const min_c = @min(tp, @min(max_frames, total_frames));
    const even_c = (count / tp) * tp;
    count = @max(min_c, even_c);
    if (count == 0) count = 1;

    const indices = try allocator.alloc(usize, count);
    if (count == 1) {
        indices[0] = 0;
    } else {
        const span = @as(f64, @floatFromInt(total_frames - 1));
        const denom = @as(f64, @floatFromInt(count - 1));
        for (0..count) |k| {
            if (k == count - 1) {
                indices[k] = total_frames - 1;
            } else {
                indices[k] = @intFromFloat(span * @as(f64, @floatFromInt(k)) / denom);
            }
        }
    }
    return indices;
}

// =============================================================================
// Weight Pointer Structs (populated directly by weights.zig / engine.zig)
// =============================================================================

pub const VisionLayerWeights = struct {
    norm1_w: u64 = 0, // [1536] BF16
    norm1_b: u64 = 0, // [1536] BF16

    // Either populate fused qkv_w/qkv_b ([4608, 1536], [4608])
    // OR populate raw HF separate q_w/q_b, k_w/k_b, v_w/v_b ([1536, 1536], [1536]).
    qkv_w: u64 = 0,
    qkv_b: u64 = 0,
    q_w: u64 = 0,
    q_b: u64 = 0,
    k_w: u64 = 0,
    k_b: u64 = 0,
    v_w: u64 = 0,
    v_b: u64 = 0,

    proj_w: u64 = 0,  // [1536, 1536] BF16
    proj_b: u64 = 0,  // [1536] BF16

    norm2_w: u64 = 0, // [1536] BF16
    norm2_b: u64 = 0, // [1536] BF16
    fc1_w: u64 = 0,   // [8960, 1536] BF16
    fc1_b: u64 = 0,   // [8960] BF16
    fc2_w: u64 = 0,   // [1536, 8960] BF16
    fc2_b: u64 = 0,   // [1536] BF16
};

pub const VisionWeightPtrs = struct {
    patch_embedding_w: u64 = 0,          // [1536, 1176] BF16
    position_embedding_table_w: u64 = 0, // [1024, 1536] BF16
    ln_pre_w: u64 = 0,                   // [1536] BF16
    ln_pre_b: u64 = 0,                   // [1536] BF16
    layers: [constants.VISION_LAYERS]VisionLayerWeights = @splat(.{}),
    ln_post_w: u64 = 0,                  // [1536] BF16
    ln_post_b: u64 = 0,                  // [1536] BF16
    adapter_fc1_w: u64 = 0,              // [4096, 6144] BF16 (no bias)
    adapter_fc2_w: u64 = 0,              // [4096, 4096] BF16 (no bias)
    vision_projection_w: u64 = 0,        // [8192, 4096] BF16 (no bias)
    use_ij_pos_encoding: bool = false,
    // Set true if q_proj/k_proj (or fused qkv_proj) rows were pre-interleaved
    // for (2i, 2i+1) RoPE pairing; leave false for raw HF safetensors weights.
    rope_interleaved: bool = false,
};

pub const AudioConvBlockWeights = struct {
    conv_w: u64 = 0, // [W, 1, 7] BF16
    conv_b: u64 = 0, // [W] BF16
    norm_w: u64 = 0, // [W] BF16
    fc1_w: u64 = 0,  // [4*W, W] BF16
    fc1_b: u64 = 0,  // [4*W] BF16
    fc2_w: u64 = 0,  // [W, 4*W] BF16
    fc2_b: u64 = 0,  // [W] BF16
};

pub const AudioStageWeights = struct {
    patch_proj_w: u64 = 0, // [W, patch_size * in_ch] BF16
    patch_proj_b: u64 = 0, // [W] BF16
    patch_norm_w: u64 = 0, // [W] BF16
    blocks: [2]AudioConvBlockWeights = @splat(.{}),
};

pub const AudioWeightPtrs = struct {
    stages: [constants.AUDIO_STAGES]AudioStageWeights = @splat(.{}),
    norm_w: u64 = 0,           // [2048] BF16
    proj_w: u64 = 0,           // [8192, 2048] BF16
    proj_b: u64 = 0,           // [8192] BF16
    post_proj_norm_w: u64 = 0, // [8192] BF16
};

// =============================================================================
// Return types
// =============================================================================

pub const EncodedMedia = struct {
    gpu_buf: metal.Buffer, // [num_tokens, 8192] BF16
    num_tokens: usize,

    pub fn deinit(self: EncodedMedia, ctx: *metal.Context) void {
        ctx.freeBuf(self.gpu_buf);
    }
};

pub const EncodedVideo = struct {
    gpu_buf: metal.Buffer, // [num_tokens, 8192] BF16
    num_tokens: usize,
    timestamps: []f64,     // [grid_thw[0]] seconds (one per temporal group)
    tokens_per_group: usize,
    grid_thw: [3]usize,    // [T, grid_h, grid_w]

    pub fn deinit(self: EncodedVideo, ctx: *metal.Context, allocator: std.mem.Allocator) void {
        ctx.freeBuf(self.gpu_buf);
        allocator.free(self.timestamps);
    }
};

// =============================================================================
// Kernel Parameter Structs (exact layout match with kernels_vision/audio.metal)
// =============================================================================

const VisionPosEmbParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    table_size: i32,
    dim: i32,
    use_ij: u32,
};

const VisionLNParams = extern struct {
    N: i32,
    D: i32,
    eps: f32,
};

const VisionLinearParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    flags: u32,
    out_stride: i32,
    out_col_offset: i32,
};

const VisionRopeParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    num_heads: i32,
    head_dim: i32,
    q_row_stride: i32,
    k_row_stride: i32,
    theta: f32,
    interleaved: u32,
};

const VisionSdpaParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    num_heads: i32,
    head_dim: i32,
    window_size: i32,
    num_tile_c: i32,
    q_row_stride: i32,
    k_row_stride: i32,
    v_row_stride: i32,
    o_row_stride: i32,
    scale: f32,
};

const VisionShuffleParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    D: i32,
};

const WeightlessRmsParams = extern struct {
    N: i32,
    D: i32,
    eps: f32,
};

const AudioLinearParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    flags: u32,
};

const AudioRmsParams = extern struct {
    L: i32,
    D: i32,
    eps: f32,
};

const AudioConvParams = extern struct {
    L: i32,
    C: i32,
};

const LINEAR_BIAS: u32 = 1;
const LINEAR_GELU: u32 = 2;
const LINEAR_RESIDUAL: u32 = 4;

// =============================================================================
// BF16 Conversion Helpers (IEEE 754 Round-to-Nearest-Even)
// =============================================================================

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        // Preserve NaN as quiet NaN
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub inline fn bf16ToF32(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

/// Pack two RGB888 frames (or the same frame twice for still images) into Muse Spark's
/// [grid_h * grid_w, 2 * 3 * 14 * 14] BF16 patch matrix with (pixel/255 - 0.5) / 0.5 normalization.
fn packTemporalPatchesBf16(
    frame0_rgb: [*]const u8,
    frame1_rgb: [*]const u8,
    width: usize,
    height: usize,
    out_bf16: []u16,
) void {
    const p = constants.VISION_PATCH_SIZE; // 14
    const gh = height / p;
    const gw = width / p;
    const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * p * p; // 1176
    tiger.assertAlways(out_bf16.len >= gh * gw * patch_dim, "packTemporalPatchesBf16 buffer size");

    // Precompute exact normalized BF16 lookup table for 0..255
    var lut: [256]u16 = undefined;
    for (0..256) |v| {
        const f: f32 = (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
        lut[v] = f32ToBf16(f);
    }

    const frames = [2][*]const u8{ frame0_rgb, frame1_rgb };
    for (0..gh) |r| {
        for (0..gw) |c| {
            const patch_base = (r * gw + c) * patch_dim;
            var dst_idx: usize = patch_base;
            for (0..2) |t_idx| {
                const fr = frames[t_idx];
                for (0..3) |ch| {
                    for (0..p) |py| {
                        const img_y = r * p + py;
                        const row_off = (img_y * width + c * p) * 3 + ch;
                        for (0..p) |px| {
                            out_bf16[dst_idx] = lut[fr[row_off + px * 3]];
                            dst_idx += 1;
                        }
                    }
                }
            }
        }
    }
}

inline fn divCeil(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

// =============================================================================
// MultimodalEncoder
// =============================================================================

pub const MultimodalEncoder = struct {
    ctx: *metal.Context,
    at: metal.ArgTable,

    vision_weights: ?VisionWeightPtrs,
    audio_weights: ?AudioWeightPtrs,

    // Vision Metal 4.1 pipelines
    p_vis_pos_emb: ?metal.Pipeline = null,
    p_vis_ln: ?metal.Pipeline = null,
    p_vis_linear: ?metal.Pipeline = null,
    p_vis_linear_v2: ?metal.Pipeline = null,
    p_vis_rope2d: ?metal.Pipeline = null,
    p_vis_sdpa: ?metal.Pipeline = null,
    p_vis_shuffle: ?metal.Pipeline = null,
    p_perception_rms: ?metal.Pipeline = null,
    use_nax_v2: bool = false,

    // Audio Metal 4.1 pipelines
    p_aud_linear: ?metal.Pipeline = null,
    p_aud_rms: ?metal.Pipeline = null,
    p_aud_dwconv: ?metal.Pipeline = null,

    pub fn init(
        ctx: *metal.Context,
        vision_weights: ?VisionWeightPtrs,
        audio_weights: ?AudioWeightPtrs,
    ) !MultimodalEncoder {
        var self = MultimodalEncoder{
            .ctx = ctx,
            .at = try ctx.argTable(8),
            .vision_weights = vision_weights,
            .audio_weights = audio_weights,
        };
        errdefer self.deinit();

        if (vision_weights != null or audio_weights != null) {
            self.p_perception_rms = try ctx.pipeline("weightless_rms_norm_bf16");
        }
        if (vision_weights != null) {
            self.p_vis_pos_emb = try ctx.pipeline("vision_add_pos_emb");
            self.p_vis_ln = try ctx.pipeline("vision_layer_norm");
            self.p_vis_linear = try ctx.pipeline("vision_linear_bias_bf16");
            self.p_vis_linear_v2 = try ctx.pipeline("vision_linear_bias_bf16_v2");
            self.p_vis_rope2d = try ctx.pipeline("vision_rope2d");
            self.p_vis_sdpa = try ctx.pipeline("vision_sdpa_window_or_full");
            self.p_vis_shuffle = try ctx.pipeline("vision_pixel_shuffle_2x2");
        }
        if (audio_weights != null) {
            self.p_aud_linear = try ctx.pipeline("audio_linear_bias_bf16");
            self.p_aud_rms = try ctx.pipeline("audio_rms_norm_bf16");
            self.p_aud_dwconv = try ctx.pipeline("audio_causal_dwconv1d_bf16");
        }
        return self;
    }

    pub fn deinit(self: *MultimodalEncoder) void {
        if (self.p_vis_pos_emb) |p| p.deinit();
        if (self.p_vis_ln) |p| p.deinit();
        if (self.p_vis_linear) |p| p.deinit();
        if (self.p_vis_linear_v2) |p| p.deinit();
        if (self.p_vis_rope2d) |p| p.deinit();
        if (self.p_vis_sdpa) |p| p.deinit();
        if (self.p_vis_shuffle) |p| p.deinit();
        if (self.p_perception_rms) |p| p.deinit();
        if (self.p_aud_linear) |p| p.deinit();
        if (self.p_aud_rms) |p| p.deinit();
        if (self.p_aud_dwconv) |p| p.deinit();
        self.at.deinit();
    }

    // -------------------------------------------------------------------------
    // Vision encoding helpers
    // -------------------------------------------------------------------------

    fn dispatchVisionLinear(
        self: *MultimodalEncoder,
        a_addr: u64,
        w_addr: u64,
        c_addr: u64,
        bias_addr: u64,
        res_addr: u64,
        M: usize,
        N: usize,
        K: usize,
        flags: u32,
        out_stride: usize,
        out_col_offset: usize,
    ) void {
        const use_v2 = self.use_nax_v2 and M >= 64 and self.p_vis_linear_v2 != null;
        const pipe = if (use_v2) self.p_vis_linear_v2.? else self.p_vis_linear.?;
        const params = VisionLinearParams{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .flags = flags,
            .out_stride = @intCast(out_stride),
            .out_col_offset = @intCast(out_col_offset),
        };
        const p_addr = self.ctx.pushConstants(VisionLinearParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, if (bias_addr != 0) bias_addr else c_addr);
        self.at.setAddr(4, if (res_addr != 0) res_addr else c_addr);
        self.at.setAddr(5, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        const tile_m: usize = if (use_v2) 128 else 64;
        self.ctx.dispatchTg(divCeil(N, 64), divCeil(M, tile_m), 1, pipe.simdWidth() * 4, 1, 1);
    }

    fn dispatchVisionLN(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        b_addr: u64,
        y_addr: u64,
        N: usize,
        D: usize,
    ) void {
        const pipe = self.p_vis_ln.?;
        const params = VisionLNParams{
            .N = @intCast(N),
            .D = @intCast(D),
            .eps = constants.VISION_LN_EPS,
        };
        const p_addr = self.ctx.pushConstants(VisionLNParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, b_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(N), 1, 1, 256, 1, 1);
    }

    fn dispatchWeightlessRms(
        self: *MultimodalEncoder,
        x_addr: u64,
        y_addr: u64,
        N: usize,
        D: usize,
        eps: f32,
    ) void {
        const pipe = self.p_perception_rms.?;
        const params = WeightlessRmsParams{
            .N = @intCast(N),
            .D = @intCast(D),
            .eps = eps,
        };
        const p_addr = self.ctx.pushConstants(WeightlessRmsParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, y_addr);
        self.at.setAddr(2, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(N), 1, 1, 256, 1, 1);
    }

    /// Encode one spatial grid `[grid_h * grid_w, 1176]` of BF16 patches into
    /// `[num_tokens, 8192]` BF16 at `dst_gpu_addr` (after full 50L ViT + pixel shuffle +
    /// VisionAdapter + vision_projection + perception_emb_norm).
    fn encodeVisionGroupInto(
        self: *MultimodalEncoder,
        patches_gpu_addr: u64,
        grid_h: usize,
        grid_w: usize,
        dst_gpu_addr: u64,
        scratch_h: u64,
        scratch_norm: u64,
        scratch_qkv: u64,
        scratch_attn: u64,
        scratch_mlp: u64,
        scratch_shuf: u64,
        scratch_ad1: u64,
        scratch_ad2: u64,
    ) !void {
        const vw = self.vision_weights orelse return error.VisionWeightsNotLoaded;
        const n_patches = grid_h * grid_w;
        const n_tokens = (grid_h / constants.VISION_MERGE_SIZE) * (grid_w / constants.VISION_MERGE_SIZE);
        const D = constants.VISION_HIDDEN; // 1536
        const MLP_D = constants.VISION_INTERMEDIATE; // 8960
        const PATCH_DIM = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE; // 1176

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        // 1. patch_embedding: [N, 1176] -> [N, 1536]
        self.dispatchVisionLinear(
            patches_gpu_addr, vw.patch_embedding_w, scratch_h, 0, 0,
            n_patches, D, PATCH_DIM, 0, D, 0,
        );
        self.ctx.barrier();

        // 2. Bilinear position embedding + add
        {
            const pipe = self.p_vis_pos_emb.?;
            const params = VisionPosEmbParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .table_size = @intCast(constants.VISION_POS_GRID),
                .dim = @intCast(D),
                .use_ij = if (vw.use_ij_pos_encoding) 1 else 0,
            };
            const p_addr = self.ctx.pushConstants(VisionPosEmbParams, &params);
            self.at.setAddr(0, scratch_h);
            self.at.setAddr(1, vw.position_embedding_table_w);
            self.at.setAddr(2, p_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(D), @intCast(n_patches), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        // 3. ln_pre (in-place via scratch_norm -> copy or swap; write to scratch_norm then swap ptrs)
        // Use ping-pong: after ln_pre, current hidden state is in `h_cur`.
        self.dispatchVisionLN(scratch_h, vw.ln_pre_w, vw.ln_pre_b, scratch_norm, n_patches, D);
        self.ctx.barrier();
        // Copy ln_pre result back into scratch_h? No — just swap scratch_h and scratch_norm!
        var h_cur = scratch_norm;
        var norm_tmp = scratch_h;

        // Precompute window tiling dimensions (explicit usize casts prevent Zig 0.17.1 @min range narrowing overflow)
        const win_tile: usize = constants.VISION_POS_GRID; // 32
        const need_window_tiles = (grid_h > win_tile) or (grid_w > win_tile);
        const num_tile_r = (grid_h + win_tile - 1) / win_tile;
        const num_tile_c = (grid_w + win_tile - 1) / win_tile;
        const max_win_q: usize = @as(usize, @min(grid_h, win_tile)) * @as(usize, @min(grid_w, win_tile));
        const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.VISION_HEAD_DIM)));

        // 4. 50 Vision Transformer layers
        for (0..constants.VISION_LAYERS) |l| {
            const lw = vw.layers[l];
            const is_full = constants.isVisionFullAttentionLayer(l) or !need_window_tiles;

            // norm1(h_cur) -> norm_tmp
            self.dispatchVisionLN(h_cur, lw.norm1_w, lw.norm1_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            // QKV projection -> scratch_qkv
            var q_addr: u64 = undefined;
            var k_addr: u64 = undefined;
            var v_addr: u64 = undefined;
            var qkv_stride: usize = undefined;

            if (lw.qkv_w != 0) {
                // Fused [4608, 1536] -> interleaved per token [N, 4608]
                self.dispatchVisionLinear(
                    norm_tmp, lw.qkv_w, scratch_qkv, lw.qkv_b, 0,
                    n_patches, 3 * D, D, LINEAR_BIAS, 3 * D, 0,
                );
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + D * 2;
                v_addr = scratch_qkv + 2 * D * 2;
                qkv_stride = 3 * D;
            } else {
                // Separate HF q_proj, k_proj, v_proj -> contiguous Q, K, V blocks
                const block_bytes = n_patches * D * 2;
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + block_bytes;
                v_addr = scratch_qkv + 2 * block_bytes;
                qkv_stride = D;
                self.dispatchVisionLinear(norm_tmp, lw.q_w, q_addr, lw.q_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.k_w, k_addr, lw.k_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.v_w, v_addr, lw.v_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
            }
            self.ctx.barrier();

            // Axial 2D RoPE on Q and K
            {
                const pipe = self.p_vis_rope2d.?;
                const rp = VisionRopeParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .theta = constants.VISION_ROPE_THETA,
                    .interleaved = if (vw.rope_interleaved) 1 else 0,
                };
                const rp_addr = self.ctx.pushConstants(VisionRopeParams, &rp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, rp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const total_pairs = constants.VISION_HEADS * (constants.VISION_HEAD_DIM / 2);
                self.ctx.dispatchThreads(@intCast(total_pairs), @intCast(n_patches), 1, 32, 8, 1);
                self.ctx.barrier();
            }

            // FlashAttention SDPA (full or 32x32 window-tiled) -> scratch_attn
            {
                const pipe = self.p_vis_sdpa.?;
                const sp = VisionSdpaParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .window_size = if (is_full) 0 else @intCast(win_tile),
                    .num_tile_c = if (is_full) 1 else @intCast(num_tile_c),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .v_row_stride = @intCast(qkv_stride),
                    .o_row_stride = @intCast(D),
                    .scale = sdpa_scale,
                };
                const sp_addr = self.ctx.pushConstants(VisionSdpaParams, &sp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, v_addr);
                self.at.setAddr(3, scratch_attn);
                self.at.setAddr(4, sp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const max_q = if (is_full) n_patches else max_win_q;
                const n_tiles: u32 = if (is_full) 1 else @intCast(num_tile_r * num_tile_c);
                self.ctx.dispatchTg(divCeil(max_q, 32), @intCast(constants.VISION_HEADS), n_tiles, 128, 1, 1);
                self.ctx.barrier();
            }

            // attn.proj + residual -> norm_tmp (then swap h_cur <-> norm_tmp)
            self.dispatchVisionLinear(
                scratch_attn, lw.proj_w, norm_tmp, lw.proj_b, h_cur,
                n_patches, D, D, LINEAR_BIAS | LINEAR_RESIDUAL, D, 0,
            );
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);

            // norm2(h_cur) -> norm_tmp
            self.dispatchVisionLN(h_cur, lw.norm2_w, lw.norm2_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            // mlp.fc1 + bias + GELU -> scratch_mlp
            self.dispatchVisionLinear(
                norm_tmp, lw.fc1_w, scratch_mlp, lw.fc1_b, 0,
                n_patches, MLP_D, D, LINEAR_BIAS | LINEAR_GELU, MLP_D, 0,
            );
            self.ctx.barrier();

            // mlp.fc2 + bias + residual -> norm_tmp (then swap h_cur <-> norm_tmp)
            self.dispatchVisionLinear(
                scratch_mlp, lw.fc2_w, norm_tmp, lw.fc2_b, h_cur,
                n_patches, D, MLP_D, LINEAR_BIAS | LINEAR_RESIDUAL, D, 0,
            );
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);
        }

        // 5. ln_post -> norm_tmp
        self.dispatchVisionLN(h_cur, vw.ln_post_w, vw.ln_post_b, norm_tmp, n_patches, D);
        self.ctx.barrier();

        // 6. 2x2 pixel shuffle -> scratch_shuf [n_tokens, 6144]
        {
            const pipe = self.p_vis_shuffle.?;
            const shp = VisionShuffleParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .D = @intCast(D),
            };
            const shp_addr = self.ctx.pushConstants(VisionShuffleParams, &shp);
            self.at.setAddr(0, norm_tmp);
            self.at.setAddr(1, scratch_shuf);
            self.at.setAddr(2, shp_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(constants.VISION_OUT_HIDDEN), @intCast(n_tokens), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        // 7. VisionAdapter: fc1(6144->4096) + GELU -> scratch_ad1, fc2(4096->4096) + GELU -> scratch_ad2
        self.dispatchVisionLinear(
            scratch_shuf, vw.adapter_fc1_w, scratch_ad1, 0, 0,
            n_tokens, constants.VISION_ADAPTER_HIDDEN, constants.VISION_OUT_HIDDEN, LINEAR_GELU,
            constants.VISION_ADAPTER_HIDDEN, 0,
        );
        self.ctx.barrier();

        self.dispatchVisionLinear(
            scratch_ad1, vw.adapter_fc2_w, scratch_ad2, 0, 0,
            n_tokens, constants.VISION_ADAPTER_HIDDEN, constants.VISION_ADAPTER_HIDDEN, LINEAR_GELU,
            constants.VISION_ADAPTER_HIDDEN, 0,
        );
        self.ctx.barrier();

        // 8. vision_projection (4096->8192) -> scratch_mlp (reused; note MLP_D=8960 >= 8192, n_patches >= n_tokens)
        self.dispatchVisionLinear(
            scratch_ad2, vw.vision_projection_w, scratch_mlp, 0, 0,
            n_tokens, constants.HIDDEN_SIZE, constants.VISION_ADAPTER_HIDDEN, 0,
            constants.HIDDEN_SIZE, 0,
        );
        self.ctx.barrier();

        // 9. perception_emb_norm (WeightlessRMSNorm, eps=1e-5) -> dst_gpu_addr
        self.dispatchWeightlessRms(scratch_mlp, dst_gpu_addr, n_tokens, constants.HIDDEN_SIZE, constants.RMS_NORM_EPS);

        self.ctx.encEnd();
        _ = try self.ctx.submitAndWait();
    }

    /// Encode pre-packed BF16 patches `[grid_h * grid_w, 1176]` into `[N_tok, 8192]` BF16.
    pub fn encodeVisionPatches(
        self: *MultimodalEncoder,
        patches_bf16: []const u16,
        grid_h: usize,
        grid_w: usize,
    ) !EncodedMedia {
        tiger.assertAlways(grid_h % constants.VISION_MERGE_SIZE == 0 and grid_w % constants.VISION_MERGE_SIZE == 0, "vision grid divisible by merge_size");
        const n_patches = grid_h * grid_w;
        const n_tokens = (grid_h / constants.VISION_MERGE_SIZE) * (grid_w / constants.VISION_MERGE_SIZE);
        const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;
        tiger.assertAlways(patches_bf16.len == n_patches * patch_dim, "patches_bf16 exact length");

        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;

        const patch_buf = try self.ctx.allocBuf(n_patches * patch_dim * 2);
        defer self.ctx.freeBuf(patch_buf);
        @memcpy(patch_buf.slice(u16)[0..patches_bf16.len], patches_bf16);

        // Allocate reusable workspace buffers
        const b_h = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_h);
        const b_norm = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_norm);
        const b_qkv = try self.ctx.allocBuf(n_patches * 3 * D * 2);
        defer self.ctx.freeBuf(b_qkv);
        const b_attn = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_attn);
        const b_mlp = try self.ctx.allocBuf(@max(n_patches * MLP_D, n_tokens * constants.HIDDEN_SIZE) * 2);
        defer self.ctx.freeBuf(b_mlp);
        const b_shuf = try self.ctx.allocBuf(n_tokens * constants.VISION_OUT_HIDDEN * 2);
        defer self.ctx.freeBuf(b_shuf);
        const b_ad1 = try self.ctx.allocBuf(n_tokens * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad1);
        const b_ad2 = try self.ctx.allocBuf(n_tokens * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad2);

        const out_buf = try self.ctx.allocBuf(n_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        try self.encodeVisionGroupInto(
            patch_buf.gpuAddr(), grid_h, grid_w, out_buf.gpuAddr(),
            b_h.gpuAddr(), b_norm.gpuAddr(), b_qkv.gpuAddr(), b_attn.gpuAddr(),
            b_mlp.gpuAddr(), b_shuf.gpuAddr(), b_ad1.gpuAddr(), b_ad2.gpuAddr(),
        );
        return .{ .gpu_buf = out_buf, .num_tokens = n_tokens };
    }

    /// Resize an RGB888 image using Lanczos and encode into `[N_tok, 8192]` BF16 on GPU.
    pub fn encodeImagePixels(
        self: *MultimodalEncoder,
        allocator: std.mem.Allocator,
        rgb_u8: []const u8,
        width: usize,
        height: usize,
    ) !EncodedMedia {
        const token_patch = constants.VISION_PATCH_SIZE * constants.VISION_MERGE_SIZE; // 28
        const tgt = try findResizeTarget(height, width, token_patch, token_patch, 1, constants.MAX_IMAGE_TOKENS);

        const resized = try allocator.alloc(u8, tgt.target_h * tgt.target_w * 3);
        defer allocator.free(resized);
        if (media_resize_lanczos_rgb(
            rgb_u8.ptr, @intCast(width), @intCast(height),
            @intCast(tgt.target_w), @intCast(tgt.target_h), resized.ptr,
        ) != 0) {
            return error.ImageResizeFailed;
        }

        const grid_h = tgt.target_h / constants.VISION_PATCH_SIZE;
        const grid_w = tgt.target_w / constants.VISION_PATCH_SIZE;
        const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;
        const patches = try allocator.alloc(u16, grid_h * grid_w * patch_dim);
        defer allocator.free(patches);
        packTemporalPatchesBf16(resized.ptr, resized.ptr, tgt.target_w, tgt.target_h, patches);

        return self.encodeVisionPatches(patches, grid_h, grid_w);
    }

    /// Decode an image from local path / data URI / http(s) URL and encode into `[N_tok, 8192]` BF16.
    pub fn encodeImage(
        self: *MultimodalEncoder,
        allocator: std.mem.Allocator,
        src: [:0]const u8,
    ) !EncodedMedia {
        var rgb_ptr: ?[*]u8 = null;
        var w: i32 = 0;
        var h: i32 = 0;
        if (media_decode_image_rgb(src.ptr, &rgb_ptr, &w, &h) != 0 or rgb_ptr == null or w <= 0 or h <= 0) {
            return error.ImageDecodeFailed;
        }
        defer media_free(rgb_ptr);
        const uw: usize = @intCast(w);
        const uh: usize = @intCast(h);
        return self.encodeImagePixels(allocator, rgb_ptr.?[0 .. uw * uh * 3], uw, uh);
    }

    /// Decode a video (local path / data URI / http(s) URL) at `fps` and encode all temporal groups
    /// into `[N_tok, 8192]` BF16 plus per-group timestamps.
    pub fn encodeVideo(
        self: *MultimodalEncoder,
        allocator: std.mem.Allocator,
        src: [:0]const u8,
        fps: f64,
    ) !EncodedVideo {
        var frames_ptr: ?[*]u8 = null;
        var ts_ptr: ?[*]f64 = null;
        var num_frames_i: i32 = 0;
        var w_i: i32 = 0;
        var h_i: i32 = 0;

        if (media_decode_video_frames(
            src.ptr, fps, @intCast(constants.MAX_VIDEO_FRAMES),
            &frames_ptr, &num_frames_i, &w_i, &h_i, &ts_ptr,
        ) != 0 or frames_ptr == null or ts_ptr == null or num_frames_i <= 0 or w_i <= 0 or h_i <= 0) {
            return error.VideoDecodeFailed;
        }
        defer media_free(frames_ptr);
        defer media_free(ts_ptr);

        const num_frames: usize = @intCast(num_frames_i);
        const src_w: usize = @intCast(w_i);
        const src_h: usize = @intCast(h_i);
        const src_frame_bytes = src_w * src_h * 3;

        const token_patch = constants.VISION_PATCH_SIZE * constants.VISION_MERGE_SIZE; // 28
        const tgt = try findResizeTarget(src_h, src_w, token_patch, token_patch, 1, constants.MAX_VIDEO_FRAME_TOKENS);
        const dst_frame_bytes = tgt.target_h * tgt.target_w * 3;
        const grid_h = tgt.target_h / constants.VISION_PATCH_SIZE;
        const grid_w = tgt.target_w / constants.VISION_PATCH_SIZE;
        const n_patches = grid_h * grid_w;
        const tokens_per_group = tgt.num_tokens;

        const tp = constants.VISION_TEMPORAL_PATCH; // 2
        const grid_t = (num_frames + tp - 1) / tp;
        const total_tokens = grid_t * tokens_per_group;

        // Per-group timestamps: times[::2] (matching video_processing.py:211)
        const group_ts = try allocator.alloc(f64, grid_t);
        errdefer allocator.free(group_ts);
        for (0..grid_t) |g| {
            group_ts[g] = ts_ptr.?[g * tp];
        }

        // Reusable resize buffers for the 2 frames in each temporal group
        const rf0 = try allocator.alloc(u8, dst_frame_bytes);
        defer allocator.free(rf0);
        const rf1 = try allocator.alloc(u8, dst_frame_bytes);
        defer allocator.free(rf1);

        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;
        const patch_dim = tp * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;

        // Allocate single-group scratch buffers once and reuse across all temporal groups
        const patch_buf = try self.ctx.allocBuf(n_patches * patch_dim * 2);
        defer self.ctx.freeBuf(patch_buf);
        const b_h = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_h);
        const b_norm = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_norm);
        const b_qkv = try self.ctx.allocBuf(n_patches * 3 * D * 2);
        defer self.ctx.freeBuf(b_qkv);
        const b_attn = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_attn);
        const b_mlp = try self.ctx.allocBuf(@max(n_patches * MLP_D, tokens_per_group * constants.HIDDEN_SIZE) * 2);
        defer self.ctx.freeBuf(b_mlp);
        const b_shuf = try self.ctx.allocBuf(tokens_per_group * constants.VISION_OUT_HIDDEN * 2);
        defer self.ctx.freeBuf(b_shuf);
        const b_ad1 = try self.ctx.allocBuf(tokens_per_group * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad1);
        const b_ad2 = try self.ctx.allocBuf(tokens_per_group * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad2);

        const out_buf = try self.ctx.allocBuf(total_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        const group_out_bytes = tokens_per_group * constants.HIDDEN_SIZE * 2;
        for (0..grid_t) |g| {
            const idx0 = g * tp;
            // Repeat last frame if num_frames is odd (video_processing.py:176-177)
            const idx1 = @min(idx0 + 1, num_frames - 1);
            const src0 = frames_ptr.? + idx0 * src_frame_bytes;
            const src1 = frames_ptr.? + idx1 * src_frame_bytes;

            if (media_resize_lanczos_rgb(src0, w_i, h_i, @intCast(tgt.target_w), @intCast(tgt.target_h), rf0.ptr) != 0) {
                return error.VideoResizeFailed;
            }
            if (idx1 == idx0) {
                @memcpy(rf1, rf0);
            } else if (media_resize_lanczos_rgb(src1, w_i, h_i, @intCast(tgt.target_w), @intCast(tgt.target_h), rf1.ptr) != 0) {
                return error.VideoResizeFailed;
            }

            packTemporalPatchesBf16(rf0.ptr, rf1.ptr, tgt.target_w, tgt.target_h, patch_buf.slice(u16)[0 .. n_patches * patch_dim]);

            try self.encodeVisionGroupInto(
                patch_buf.gpuAddr(), grid_h, grid_w, out_buf.gpuAddr() + g * group_out_bytes,
                b_h.gpuAddr(), b_norm.gpuAddr(), b_qkv.gpuAddr(), b_attn.gpuAddr(),
                b_mlp.gpuAddr(), b_shuf.gpuAddr(), b_ad1.gpuAddr(), b_ad2.gpuAddr(),
            );
        }

        return .{
            .gpu_buf = out_buf,
            .num_tokens = total_tokens,
            .timestamps = group_ts,
            .tokens_per_group = tokens_per_group,
            .grid_thw = .{ grid_t, grid_h, grid_w },
        };
    }

    // -------------------------------------------------------------------------
    // Audio encoding helpers
    // -------------------------------------------------------------------------

    fn dispatchAudioLinear(
        self: *MultimodalEncoder,
        a_addr: u64,
        w_addr: u64,
        c_addr: u64,
        bias_addr: u64,
        res_addr: u64,
        M: usize,
        N: usize,
        K: usize,
        flags: u32,
    ) void {
        const pipe = self.p_aud_linear.?;
        const params = AudioLinearParams{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .flags = flags,
        };
        const p_addr = self.ctx.pushConstants(AudioLinearParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, if (bias_addr != 0) bias_addr else c_addr);
        self.at.setAddr(4, if (res_addr != 0) res_addr else c_addr);
        self.at.setAddr(5, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(divCeil(N, 64), divCeil(M, 64), 1, pipe.simdWidth() * 4, 1, 1);
    }

    fn dispatchAudioRms(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        L: usize,
        D: usize,
    ) void {
        const pipe = self.p_aud_rms.?;
        const params = AudioRmsParams{
            .L = @intCast(L),
            .D = @intCast(D),
            .eps = constants.AUDIO_RMS_EPS,
        };
        const p_addr = self.ctx.pushConstants(AudioRmsParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(L), 1, 1, 256, 1, 1);
    }

    fn dispatchAudioDwConv(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        b_addr: u64,
        y_addr: u64,
        L: usize,
        C: usize,
    ) void {
        const pipe = self.p_aud_dwconv.?;
        const params = AudioConvParams{
            .L = @intCast(L),
            .C = @intCast(C),
        };
        const p_addr = self.ctx.pushConstants(AudioConvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, b_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(divCeil(C, 256), divCeil(L, 16), 1, 256, 1, 1);
    }

    /// Encode a 24 kHz mono Float32 PCM waveform through the 4-stage causal waveform pyramid +
    /// norm + proj(2048->8192) + post_proj_norm + perception_emb_norm -> `[N_tok, 8192]` BF16.
    pub fn encodeAudioPcm(
        self: *MultimodalEncoder,
        pcm_f32: []const f32,
    ) !EncodedMedia {
        const aw = self.audio_weights orelse return error.AudioWeightsNotLoaded;
        if (pcm_f32.len == 0) return error.EmptyAudioWaveform;

        const spt = constants.AUDIO_SAMPLES_PER_TOKEN; // 1920
        const num_tokens = (pcm_f32.len + spt - 1) / spt;
        const padded_len = num_tokens * spt;

        // Peak activation size across all 4 stages:
        // Stage 0: L = padded_len / 16 = 120 * T, W = 256, MLP = 1024 -> 120 * 1024 * T elems
        // Stage 1: L = 20 * T, W = 512, MLP = 2048 -> 20 * 2048 * T elems
        // Stage 2: L = 4 * T, W = 1024, MLP = 4096 -> 4 * 4096 * T elems
        // Stage 3: L = T, W = 2048, MLP = 8192 -> 8192 * T elems
        // Final proj: T * 8192 elems
        const s0_L = padded_len / constants.AUDIO_PATCH_SIZES[0];
        const max_act_elems = @max(padded_len, @max(s0_L * constants.AUDIO_HIDDEN_SIZES[0], num_tokens * constants.HIDDEN_SIZE));
        const max_mlp_elems = @max(s0_L * (constants.AUDIO_HIDDEN_SIZES[0] * 4), num_tokens * constants.HIDDEN_SIZE);

        const buf_a = try self.ctx.allocBuf(max_act_elems * 2);
        defer self.ctx.freeBuf(buf_a);
        const buf_b = try self.ctx.allocBuf(max_act_elems * 2);
        defer self.ctx.freeBuf(buf_b);
        const buf_mlp = try self.ctx.allocBuf(max_mlp_elems * 2);
        defer self.ctx.freeBuf(buf_mlp);

        const out_buf = try self.ctx.allocBuf(num_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        // Cast waveform to BF16 and right-zero-pad to multiple of 1920
        const dst_in = buf_a.slice(u16);
        for (pcm_f32, 0..) |sample, i| {
            dst_in[i] = f32ToBf16(sample);
        }
        @memset(dst_in[pcm_f32.len..padded_len], 0);

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        var cur_addr = buf_a.gpuAddr();
        var tmp_addr = buf_b.gpuAddr();
        var cur_L = padded_len;
        var cur_ch: usize = 1;

        for (0..constants.AUDIO_STAGES) |s| {
            const st = aw.stages[s];
            const patch_sz = constants.AUDIO_PATCH_SIZES[s];
            const width = constants.AUDIO_HIDDEN_SIZES[s];
            const next_L = cur_L / patch_sz;
            const k_in = cur_ch * patch_sz;

            // PatchEmbedder: zero-copy reshape [cur_L, cur_ch] -> [next_L, patch_sz * cur_ch]
            // proj -> tmp_addr, norm -> cur_addr
            self.dispatchAudioLinear(cur_addr, st.patch_proj_w, tmp_addr, st.patch_proj_b, 0, next_L, width, k_in, LINEAR_BIAS);
            self.ctx.barrier();
            self.dispatchAudioRms(tmp_addr, st.patch_norm_w, cur_addr, next_L, width);
            self.ctx.barrier();

            // 2 x AudioConvBlock: residual + mlp(norm(conv(pad(x))))
            const mlp_dim = width * 4;
            for (0..constants.AUDIO_DEPTHS[s]) |b_idx| {
                const blk = st.blocks[b_idx];
                // 1. depthwise causal conv1d: cur_addr -> buf_mlp [next_L, width]
                self.dispatchAudioDwConv(cur_addr, blk.conv_w, blk.conv_b, buf_mlp.gpuAddr(), next_L, width);
                self.ctx.barrier();
                // 2. rms_norm (eps=1e-6): buf_mlp -> tmp_addr [next_L, width]
                self.dispatchAudioRms(buf_mlp.gpuAddr(), blk.norm_w, tmp_addr, next_L, width);
                self.ctx.barrier();
                // 3. mlp.fc1 + bias + GELU: tmp_addr -> buf_mlp [next_L, 4*width]
                self.dispatchAudioLinear(
                    tmp_addr, blk.fc1_w, buf_mlp.gpuAddr(), blk.fc1_b, 0,
                    next_L, mlp_dim, width, LINEAR_BIAS | LINEAR_GELU,
                );
                self.ctx.barrier();
                // 4. mlp.fc2 + bias + residual(cur_addr): buf_mlp -> tmp_addr [next_L, width]
                self.dispatchAudioLinear(
                    buf_mlp.gpuAddr(), blk.fc2_w, tmp_addr, blk.fc2_b, cur_addr,
                    next_L, width, mlp_dim, LINEAR_BIAS | LINEAR_RESIDUAL,
                );
                self.ctx.barrier();
                std.mem.swap(u64, &cur_addr, &tmp_addr);
            }
            cur_L = next_L;
            cur_ch = width;
        }

        tiger.assertEq(usize, cur_L, num_tokens, "audio pyramid output length");
        tiger.assertEq(usize, cur_ch, constants.AUDIO_HIDDEN_SIZES[constants.AUDIO_STAGES - 1], "audio pyramid output dim");

        // Final head: norm(2048) -> proj(2048->8192) -> post_proj_norm(8192) -> perception_emb_norm(8192)
        self.dispatchAudioRms(cur_addr, aw.norm_w, tmp_addr, num_tokens, cur_ch);
        self.ctx.barrier();

        self.dispatchAudioLinear(
            tmp_addr, aw.proj_w, buf_mlp.gpuAddr(), aw.proj_b, 0,
            num_tokens, constants.HIDDEN_SIZE, cur_ch, LINEAR_BIAS,
        );
        self.ctx.barrier();

        self.dispatchAudioRms(buf_mlp.gpuAddr(), aw.post_proj_norm_w, tmp_addr, num_tokens, constants.HIDDEN_SIZE);
        self.ctx.barrier();

        // Shared perception_emb_norm (WeightlessRMSNorm, eps=1e-5) matching muse_spark.py:94
        self.dispatchWeightlessRms(tmp_addr, out_buf.gpuAddr(), num_tokens, constants.HIDDEN_SIZE, constants.RMS_NORM_EPS);

        self.ctx.encEnd();
        _ = try self.ctx.submitAndWait();

        return .{ .gpu_buf = out_buf, .num_tokens = num_tokens };
    }

    /// Decode an audio source (local path / data URI / http(s) URL) to 24 kHz mono Float32 PCM
    /// and encode into `[N_tok, 8192]` BF16 on GPU.
    pub fn encodeAudio(
        self: *MultimodalEncoder,
        src: [:0]const u8,
    ) !EncodedMedia {
        var pcm_ptr: ?[*]f32 = null;
        var num_samples: usize = 0;
        if (media_decode_audio_24k_mono(src.ptr, &pcm_ptr, &num_samples) != 0 or pcm_ptr == null or num_samples == 0) {
            return error.AudioDecodeFailed;
        }
        defer media_free(pcm_ptr);
        return self.encodeAudioPcm(pcm_ptr.?[0..num_samples]);
    }
};

// =============================================================================
// Unit tests
// =============================================================================

test "findResizeTarget matches image_processing.py on test-image and test-clip" {
    // test-image.jpg: 1366 x 768 -> 1344 x 756, 1296 tokens
    const img_t = try findResizeTarget(1366, 768, 28, 28, 1, constants.MAX_IMAGE_TOKENS);
    try std.testing.expectEqual(@as(usize, 1344), img_t.target_h);
    try std.testing.expectEqual(@as(usize, 756), img_t.target_w);
    try std.testing.expectEqual(@as(usize, 1296), img_t.num_tokens);

    // test-clip.mp4: 854 x 480 -> 588 x 336, 252 tokens/group
    const vid_t = try findResizeTarget(854, 480, 28, 28, 1, constants.MAX_VIDEO_FRAME_TOKENS);
    try std.testing.expectEqual(@as(usize, 588), vid_t.target_h);
    try std.testing.expectEqual(@as(usize, 336), vid_t.target_w);
    try std.testing.expectEqual(@as(usize, 252), vid_t.num_tokens);

    // Extreme aspect ratio triggering leastDistanceFit fallback
    const wide = try findResizeTarget(10, 50000, 28, 28, 1, 256);
    try std.testing.expect(wide.num_tokens >= 1 and wide.num_tokens <= 256);
}

test "sampleVideoFrameIndices matches MuseSparkVideoProcessor.sample_frames" {
    const idx = try sampleVideoFrameIndices(std.testing.allocator, 240, 30.0, 2.0, 600);
    defer std.testing.allocator.free(idx);
    const expected = [_]usize{ 0, 15, 31, 47, 63, 79, 95, 111, 127, 143, 159, 175, 191, 207, 223, 239 };
    try std.testing.expectEqualSlices(usize, &expected, idx);
}
