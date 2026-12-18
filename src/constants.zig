// Exact architectural constants for meta-models/Muse-Spark-Open-816B-A42B-NVFP4
// Verified directly from config.json and all 127 safetensors headers.

pub const MODEL_NAME = "Muse-Spark-Open-816B-A42B-NVFP4";
pub const DEFAULT_MODEL_DIR = "models/Muse-Spark-Open-816B-A42B-NVFP4";
pub const DEFAULT_PORT: u16 = 8085;

// Language backbone
pub const HIDDEN_SIZE: usize = 8192;
pub const NUM_LAYERS: usize = 62;
pub const VOCAB_SIZE: usize = 202048;
pub const NUM_Q_HEADS: usize = 128;
pub const NUM_KV_HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const Q_DIM: usize = NUM_Q_HEADS * HEAD_DIM; // 8192
pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 1024
pub const QKVG_DIM: usize = 2 * Q_DIM + 2 * KV_DIM; // 18432
pub const SLIDING_WINDOW: usize = 2048;
pub const MAX_POSITION_EMBEDDINGS: usize = 1_048_576;

pub const ROPE_THETA: f32 = 500_000.0;
pub const QK_SCALE_FACTOR: f32 = 5.4730064863875;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
pub const RESIDUAL_GATE_TEMP: f32 = 0.3;
pub const RESIDUAL_GATE_EPS: f32 = 1e-3;
pub const OUTPUT_MULTIPLIER: f32 = 0.17677669529663687;
pub const FINAL_LOGIT_SOFTCAP: f32 = 20.0;
pub const ROUTER_SCORE_EPS: f32 = 1e-15;
pub const ROUTED_SCALING_FACTOR: f32 = 1.0;

// MoE geometry
pub const MOE_HIDDEN_SIZE: usize = 4096;
pub const MOE_INTERMEDIATE_SIZE: usize = 4096;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const NVFP4_GROUP_SIZE: usize = 16;

// Special token IDs
pub const BOS_TOKEN_ID: u32 = 200000;
pub const EOS_TOKEN_ID_0: u32 = 200001; // <|end_of_text|>
pub const EOM_TOKEN_ID: u32 = 200007;   // <|eom|> (does NOT stop generation!)
pub const EOS_TOKEN_ID_1: u32 = 200008; // <|eot|>
pub const PAD_TOKEN_ID: u32 = 200018;
pub const AUDIO_TOKEN_ID: u32 = 200038; // <|audio|>
pub const VIDEO_TOKEN_ID: u32 = 200091; // <|video|>
pub const IMAGE_TOKEN_ID: u32 = 200092; // <|patch|>

// Vision tower (BF16, Rank 0)
pub const VISION_LAYERS: usize = 50;
pub const VISION_HIDDEN: usize = 1536;
pub const VISION_INTERMEDIATE: usize = 8960;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 96;
pub const VISION_PATCH_SIZE: usize = 14;
pub const VISION_TEMPORAL_PATCH: usize = 2;
pub const VISION_MERGE_SIZE: usize = 2;
pub const VISION_POS_GRID: usize = 32;
pub const VISION_LN_EPS: f32 = 1e-5;
pub const VISION_ROPE_THETA: f32 = 10_000.0;
pub const VISION_OUT_HIDDEN: usize = 6144; // 1536 * 2 * 2
pub const VISION_ADAPTER_HIDDEN: usize = 4096;
pub const MAX_IMAGE_TOKENS: usize = 4096;
pub const MAX_VIDEO_FRAME_TOKENS: usize = 256;
pub const MAX_VIDEO_FRAMES: usize = 600;

// Audio tower (BF16, Rank 0)
pub const AUDIO_STAGES: usize = 4;
pub const AUDIO_PATCH_SIZES = [4]usize{ 16, 6, 5, 4 };
pub const AUDIO_HIDDEN_SIZES = [4]usize{ 256, 512, 1024, 2048 };
pub const AUDIO_DEPTHS = [4]usize{ 2, 2, 2, 2 };
pub const AUDIO_CONV_KERNEL: usize = 7;
pub const AUDIO_SAMPLE_RATE: usize = 24_000;
pub const AUDIO_SAMPLES_PER_TOKEN: usize = 1920; // 16 * 6 * 5 * 4
pub const AUDIO_RMS_EPS: f32 = 1e-6;

/// Returns true iff layer `l` (0..61) is a full-attention (NoPE) layer.
/// Every 4th layer starting at 1 (1, 5, 9, ..., 57) plus layer 61 = 16 layers total.
pub inline fn isFullAttentionLayer(l: usize) bool {
    return (l % 4 == 1) or (l == NUM_LAYERS - 1);
}

/// Returns true iff layer `l` has BF16 (unquantized) experts in the official NVFP4 checkpoint.
pub inline fn isBf16ExpertLayer(l: usize) bool {
    return (l == 0) or (l == NUM_LAYERS - 1);
}

/// Returns true iff vision layer `l` (0..49) uses full attention (every 4th + last).
pub inline fn isVisionFullAttentionLayer(l: usize) bool {
    return ((l + 1) % 4 == 0) or (l == VISION_LAYERS - 1);
}

pub const PrecisionMode = enum {
    exact, // Default: 100% official checkpoint (BF16 dense + NVFP4 L1-60 experts)
    fp8,   // Opt-in: BF16 dense -> FP8 E4M3; L1-60 NVFP4 untouched
    nvfp4, // Opt-in: BF16 dense -> NVFP4; L1-60 NVFP4 untouched
};

pub const KvMode = enum {
    bf16, // Default: lossless BF16 global KV (32.2 GiB/Mac at 1M)
    fp8,  // 16.2 GiB/Mac at 1M
    q4,   // 8.7 GiB/Mac at 1M
};

const std = @import("std");
test "layer schedules match config.json" {
    var full_cnt: usize = 0;
    for (0..NUM_LAYERS) |l| {
        if (isFullAttentionLayer(l)) full_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 16), full_cnt);
    try std.testing.expect(!isFullAttentionLayer(0));
    try std.testing.expect(isFullAttentionLayer(1));
    try std.testing.expect(isFullAttentionLayer(5));
    try std.testing.expect(isFullAttentionLayer(61));
}
