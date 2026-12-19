const std = @import("std");
const metal = @import("metal.zig");
const rdma = @import("rdma.zig");
const constants = @import("constants.zig");
const tiger = @import("tiger.zig");
const arena = @import("arena.zig");
const safetensors = @import("safetensors.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");
const server = @import("server.zig");
const multimodal = @import("multimodal.zig");
const speculative = @import("speculative.zig");
const radix_cache = @import("radix_cache.zig");
const engine_mod = @import("engine.zig");

const Allocator = std.mem.Allocator;

const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};
const CFile = opaque {};
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) i32;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn signal(sig: c_int, handler: *const fn (c_int) callconv(.c) void) usize;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fseek(stream: *CFile, offset: c_long, whence: c_int) c_int;
extern "c" fn ftell(stream: *CFile) c_long;
extern "c" fn fclose(stream: *CFile) c_int;

const CLOCK_MONOTONIC: i32 = 6;
const SEEK_SET: c_int = 0;
const SEEK_END: c_int = 2;

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

fn defaultMetallibPath(allocator: Allocator) ![:0]u8 {
    var path_buf: [1024]u8 = undefined;
    var sz: u32 = path_buf.len;
    if (_NSGetExecutablePath(&path_buf, &sz) == 0) {
        const exe = std.mem.sliceTo(&path_buf, 0);
        if (std.mem.lastIndexOfScalar(u8, exe, '/')) |slash| {
            return std.fmt.allocPrintSentinel(allocator, "{s}/muse_spark.metallib", .{exe[0..slash]}, 0);
        }
    }
    return std.fmt.allocPrintSentinel(allocator, "zig-out/bin/muse_spark.metallib", .{}, 0);
}

fn readEntireFile(allocator: Allocator, path: []const u8) ![]u8 {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const f = fopen(path_z.ptr, "rb") orelse return error.FileNotFound;
    defer _ = fclose(f);
    if (fseek(f, 0, SEEK_END) != 0) return error.FileReadFailed;
    const sz_l = ftell(f);
    if (sz_l < 0) return error.FileReadFailed;
    if (fseek(f, 0, SEEK_SET) != 0) return error.FileReadFailed;
    const sz: usize = @intCast(sz_l);
    const buf = try allocator.alloc(u8, sz);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < sz) {
        const n = fread(buf.ptr + off, 1, sz - off, f);
        if (n == 0) return error.FileReadFailed;
        off += n;
    }
    return buf;
}

fn writeAllFile(f: *CFile, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = fwrite(bytes.ptr + off, 1, bytes.len - off, f);
        if (n == 0) return error.FileWriteFailed;
        off += n;
    }
}

fn readAllFile(f: *CFile, bytes: []u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = fread(bytes.ptr + off, 1, bytes.len - off, f);
        if (n == 0) return error.FileReadFailed;
        off += n;
    }
}

// ============================================================================
// Common Engine Flag Parsing
// ============================================================================

const CommonArgs = struct {
    engine_cfg: engine_mod.EngineConfig,
    metallib_owned: [:0]u8,
    host: []const u8 = "0.0.0.0",
    port: u16 = constants.DEFAULT_PORT,
    api_key: ?[]const u8 = null,
    prompt_len: usize = 1024,
    decode_len: u32 = 128,
    runs: usize = 6,
    warmup: usize = 1,
    prompt_file: ?[]const u8 = null,
    corpus_path: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    ref_path: ?[]const u8 = null,
    num_eval: usize = 64,
    depth: f64 = 0.5,
    passkey: []const u8 = "MUSE-7492-ALPHA",
    alloc_only: bool = false,
    spec_verify: bool = false,
};

fn parsePrecision(s: []const u8) !constants.PrecisionMode {
    if (std.mem.eql(u8, s, "exact")) return .exact;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
    return error.InvalidPrecisionMode;
}

fn parseKvMode(s: []const u8) !constants.KvMode {
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    if (std.mem.eql(u8, s, "q4")) return .q4;
    return error.InvalidKvMode;
}

fn parseCommonArgs(allocator: Allocator, argv: []const [*:0]const u8) !CommonArgs {
    var mlib_override: ?[:0]const u8 = null;
    var res = CommonArgs{
        .engine_cfg = .{
            .metallib_path = "",
        },
        .metallib_owned = undefined,
    };

    if (getenv("MUSE_API_KEY")) |env_k| {
        const ks = std.mem.span(env_k);
        if (ks.len > 0) res.api_key = ks;
    }

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--model") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.model_dir = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--mode") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.precision = try parsePrecision(std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--kv") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.kv_mode = try parseKvMode(std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--ctx") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.max_ctx = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--chunk") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.prefill_chunk = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--rank") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.rank = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--world") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.world_size = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--peer") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.peer_ip = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--rdma-port") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.rdma_port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--dev0") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.dev0 = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--dev1") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            res.engine_cfg.dev1 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--dev2") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            res.engine_cfg.dev2 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--dev3") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            res.engine_cfg.dev3 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--metallib") and i + 1 < argv.len) {
            i += 1;
            mlib_override = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--host") and i + 1 < argv.len) {
            i += 1;
            res.host = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < argv.len) {
            i += 1;
            res.port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            res.api_key = if (v.len == 0) null else v;
        } else if (std.mem.eql(u8, a, "--layers") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.load_layer_limit = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--threads") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.num_load_threads = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--split-expert-projs")) {
            res.engine_cfg.split_expert_projs_decode = true;
        } else if (std.mem.eql(u8, a, "--nax-min-batch") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.nax_min_batch = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--moe-prefill-min") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.moe_prefill_min_batch = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--no-moe-verify")) {
            res.engine_cfg.moe_verify_dedup = false;
        } else if (std.mem.eql(u8, a, "--spec") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.spec_mode = try speculative.SpecMode.parse(std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--spec-pld")) {
            res.engine_cfg.spec_pld = true;
        } else if (std.mem.eql(u8, a, "--draft-k") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.draft_k = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--draft-model") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.draft_model_dir = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--spec-verify")) {
            res.spec_verify = true;
        } else if (std.mem.eql(u8, a, "--prefix-cache")) {
            res.engine_cfg.enable_prefix_cache = true;
        } else if (std.mem.eql(u8, a, "--gemv-b1")) {
            res.engine_cfg.gemv_b1 = true;
        } else if (std.mem.eql(u8, a, "--moe-decode-v2")) {
            res.engine_cfg.moe_decode_v2 = true;
        } else if (std.mem.eql(u8, a, "--moe-compact-indirect")) {
            res.engine_cfg.moe_compact_indirect = true;
        } else if (std.mem.eql(u8, a, "--static-argtables")) {
            res.engine_cfg.static_argtables = true;
        } else if (std.mem.eql(u8, a, "--nax-v2")) {
            res.engine_cfg.nax_v2 = true;
        } else if (std.mem.eql(u8, a, "--flash-prefill-v2")) {
            res.engine_cfg.flash_prefill_v2 = true;
        } else if (std.mem.eql(u8, a, "--draft-mode") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.draft_mode = try speculative.DraftMode.parse(std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--draft-tp1")) {
            res.engine_cfg.draft_tp1 = true;
        } else if (std.mem.eql(u8, a, "--no-draft-tp1")) {
            res.engine_cfg.draft_tp1 = false;
        } else if (std.mem.eql(u8, a, "--adaptive-k")) {
            res.engine_cfg.adaptive_k = true;
        } else if (std.mem.eql(u8, a, "--precise-norms")) {
            res.engine_cfg.precise_norms = true;
        } else if (std.mem.eql(u8, a, "--paged-kv")) {
            res.engine_cfg.paged_kv = true;
        } else if (std.mem.eql(u8, a, "--max-batch") and i + 1 < argv.len) {
            i += 1;
            const mb = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
            if (mb < 1 or mb > engine_mod.MAX_BATCH_SLOTS) return error.InvalidMaxBatch;
            res.engine_cfg.max_batch = mb;
            if (mb > 1) res.engine_cfg.paged_kv = true;
        } else if (std.mem.eql(u8, a, "--qmv-fast")) {
            res.engine_cfg.qmv_fast = true;
        } else if (std.mem.eql(u8, a, "--moe-verify-v3")) {
            res.engine_cfg.moe_verify_v3 = true;
        } else if (std.mem.eql(u8, a, "--fused-weights")) {
            res.engine_cfg.fused_weights = true;
        } else if (std.mem.eql(u8, a, "--prefill-v3")) {
            res.engine_cfg.prefill_v3 = true;
        } else if (std.mem.eql(u8, a, "--prefill-v4")) {
            res.engine_cfg.prefill_v4 = true;
        } else if (std.mem.eql(u8, a, "--prefill-v5")) {
            res.engine_cfg.prefill_v5 = true;
        } else if (std.mem.eql(u8, a, "--no-prefill-v5")) {
            res.engine_cfg.prefill_v5 = false;
            res.engine_cfg.prefill_v3 = true;
        } else if (std.mem.eql(u8, a, "--moe-prefill-seg128")) {
            res.engine_cfg.moe_prefill_seg128 = true;
        } else if (std.mem.eql(u8, a, "--no-moe-prefill-seg128")) {
            res.engine_cfg.moe_prefill_seg128 = false;
        } else if (std.mem.eql(u8, a, "--flash-prefill-v4")) {
            res.engine_cfg.flash_prefill_v4 = true;
        } else if (std.mem.eql(u8, a, "--no-flash-prefill-v4")) {
            res.engine_cfg.flash_prefill_v4 = false;
        } else if (std.mem.eql(u8, a, "--rdma-stream-pp")) {
            res.engine_cfg.rdma_stream_pp = true;
        } else if (std.mem.eql(u8, a, "--no-rdma-stream-pp")) {
            res.engine_cfg.rdma_stream_pp = false;
        } else if (std.mem.eql(u8, a, "--ep-moe")) {
            res.engine_cfg.ep_moe = true;
        } else if (std.mem.eql(u8, a, "--no-ep-moe")) {
            res.engine_cfg.ep_moe = false;
        } else if (std.mem.eql(u8, a, "--flash-decode-v2")) {
            res.engine_cfg.flash_decode_v2 = true;
        } else if (std.mem.eql(u8, a, "--spec-tree") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.spec_tree_mode = try engine_mod.SpecTreeMode.parse(std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--radix-draft-cache")) {
            res.engine_cfg.radix_draft_cache = true;
        } else if (std.mem.eql(u8, a, "--batched-spec")) {
            res.engine_cfg.batched_spec = true;
        } else if (std.mem.eql(u8, a, "--mm-fast")) {
            res.engine_cfg.mm_fast = true;
        } else if (std.mem.eql(u8, a, "--batched-draft")) {
            res.engine_cfg.batched_draft = true;
            res.engine_cfg.batched_spec = true;
        } else if (std.mem.eql(u8, a, "--batched-draft-k") and i + 1 < argv.len) {
            i += 1;
            res.engine_cfg.batched_draft_k = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--lm-head-nax")) {
            res.engine_cfg.lm_head_nax = true;
        } else if (std.mem.eql(u8, a, "--draft-lm-fp8")) {
            res.engine_cfg.draft_lm_fp8 = true;
        } else if (std.mem.eql(u8, a, "--flash-decode-shared")) {
            res.engine_cfg.flash_decode_shared = true;
            res.engine_cfg.flash_decode_v2 = true;
        } else if (std.mem.eql(u8, a, "--spec-tree-16")) {
            res.engine_cfg.spec_tree_16 = true;
        } else if (std.mem.eql(u8, a, "--no-spec-tree-16")) {
            res.engine_cfg.spec_tree_16 = false;
        } else if (std.mem.eql(u8, a, "--spec-tree-adaptive")) {
            res.engine_cfg.spec_tree_adaptive = true;
        } else if (std.mem.eql(u8, a, "--no-spec-tree-adaptive")) {
            res.engine_cfg.spec_tree_adaptive = false;
        } else if (std.mem.eql(u8, a, "--batched-adaptive-k")) {
            res.engine_cfg.batched_adaptive_k = true;
        } else if (std.mem.eql(u8, a, "--no-batched-adaptive-k")) {
            res.engine_cfg.batched_adaptive_k = false;
        } else if (std.mem.eql(u8, a, "--bf16-sk2")) {
            res.engine_cfg.bf16_sk2 = true;
        } else if (std.mem.eql(u8, a, "--no-bf16-sk2")) {
            res.engine_cfg.bf16_sk2 = false;
        } else if (std.mem.eql(u8, a, "--no-gpu-first-touch")) {
            res.engine_cfg.gpu_first_touch = false;
        } else if (std.mem.eql(u8, a, "--warmup-on-start")) {
            res.engine_cfg.warmup_on_start = true;
        } else if (std.mem.eql(u8, a, "--no-warmup")) {
            res.engine_cfg.warmup_on_start = false;
        } else if (std.mem.eql(u8, a, "--slab-gib") and i + 1 < argv.len) {
            i += 1;
            const gib = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
            res.engine_cfg.max_slab_bytes = gib * 1024 * 1024 * 1024;
        } else if (std.mem.eql(u8, a, "--profile")) {
            res.engine_cfg.profile = true;
        } else if (std.mem.eql(u8, a, "--no-multimodal")) {
            res.engine_cfg.load_multimodal = false;
        } else if (std.mem.eql(u8, a, "--quiet")) {
            res.engine_cfg.verbose = false;
        } else if (std.mem.eql(u8, a, "--prompt-len") and i + 1 < argv.len) {
            i += 1;
            res.prompt_len = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--decode-len") and i + 1 < argv.len) {
            i += 1;
            res.decode_len = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--runs") and i + 1 < argv.len) {
            i += 1;
            res.runs = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--warmup") and i + 1 < argv.len) {
            i += 1;
            res.warmup = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--prompt-file") and i + 1 < argv.len) {
            i += 1;
            res.prompt_file = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--corpus") and i + 1 < argv.len) {
            i += 1;
            res.corpus_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < argv.len) {
            i += 1;
            res.out_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--ref") and i + 1 < argv.len) {
            i += 1;
            res.ref_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--num-eval") and i + 1 < argv.len) {
            i += 1;
            res.num_eval = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--depth") and i + 1 < argv.len) {
            i += 1;
            res.depth = try std.fmt.parseFloat(f64, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--passkey") and i + 1 < argv.len) {
            i += 1;
            res.passkey = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--alloc-only")) {
            res.alloc_only = true;
        }
    }

    res.metallib_owned = if (mlib_override) |p|
        try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0)
    else
        try defaultMetallibPath(allocator);
    res.engine_cfg.metallib_path = res.metallib_owned;
    return res;
}

// ============================================================================
// Subcommand 1: `serve` (OpenAI HTTP/SSE Server on Rank 0, SPMD Worker on Rank 1)
// ============================================================================

var g_active_server: ?*server.Server = null;

fn handleSignal(_: c_int) callconv(.c) void {
    if (g_active_server) |s| {
        s.stop();
    }
}

fn runServe(allocator: Allocator, argv: []const [*:0]const u8) !void {
    const args = try parseCommonArgs(allocator, argv);
    defer allocator.free(args.metallib_owned);

    var eng = try engine_mod.Engine.init(allocator, args.engine_cfg);
    defer eng.deinit();

    if (args.engine_cfg.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }

    if (args.engine_cfg.warmup_on_start) {
        try eng.warmupServePipelines();
    }

    var batch_sched_opt: ?engine_mod.EngineBatchScheduler = null;
    if (args.engine_cfg.max_batch > 1) {
        batch_sched_opt = try engine_mod.EngineBatchScheduler.init(allocator, &eng);
        try batch_sched_opt.?.start();
    }
    defer if (batch_sched_opt) |*bs| bs.deinit();

    const gen_ctx: ?*anyopaque = if (batch_sched_opt) |*bs| @ptrCast(bs) else @ptrCast(&eng);
    const gen_fn: @TypeOf(@as(server.EngineCallbacks, undefined).generate_fn) = if (batch_sched_opt != null)
        &engine_mod.EngineBatchScheduler.serverGenerateCallback
    else
        &engine_mod.Engine.serverGenerateCallback;

    var srv_inst = try server.Server.init(allocator, .{
        .host = args.host,
        .port = args.port,
        .api_key = args.api_key,
        .model_name = constants.MODEL_NAME,
        .mode = @tagName(args.engine_cfg.precision),
        .max_batch = args.engine_cfg.max_batch,
    }, .{
        .ctx = gen_ctx,
        .tokenizer = &eng.tokenizer.?,
        .ready = true,
        .generate_fn = gen_fn,
    });
    defer srv_inst.deinit();

    g_active_server = &srv_inst;
    defer g_active_server = null;
    _ = signal(SIGINT, handleSignal);
    _ = signal(SIGTERM, handleSignal);

    std.debug.print(
        "[serve] OpenAI API listening on http://{s}:{d} | model={s} | mode={s} | kv={s} | ctx={d} | spec={s} | prefix_cache={} | paged_kv={} | max_batch={d} | auth={s}\n",
        .{
            args.host,
            srv_inst.boundPort(),
            constants.MODEL_NAME,
            @tagName(args.engine_cfg.precision),
            @tagName(args.engine_cfg.kv_mode),
            args.engine_cfg.max_ctx,
            if (eng.spec) |*s| @tagName(s.mode) else "off",
            args.engine_cfg.enable_prefix_cache,
            args.engine_cfg.usePagedKv(),
            args.engine_cfg.max_batch,
            if (args.api_key != null) "bearer" else "none",
        },
    );

    srv_inst.run() catch |err| {
        std.debug.print("[serve] accept loop ended: {s}\n", .{@errorName(err)});
    };
    // Drain HTTP worker threads BEFORE stopping GPU batch scheduler thread BEFORE shutting down Rank 1 RDMA!
    srv_inst.waitAllConnections();
    if (batch_sched_opt) |*bs| bs.stopAndJoin();
    eng.shutdownCluster();
}

// ============================================================================
// Subcommand 2: `bench` (Serialized Cold Prefill & Decode Throughput Benchmark)
// ============================================================================

fn medianF64(vals: []f64) f64 {
    if (vals.len == 0) return 0.0;
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const mid = vals.len / 2;
    return if (vals.len % 2 == 1) vals[mid] else (vals[mid - 1] + vals[mid]) * 0.5;
}

fn minF64(vals: []const f64) f64 {
    if (vals.len == 0) return 0.0;
    var best = vals[0];
    for (vals[1..]) |v| {
        if (v < best) best = v;
    }
    return best;
}

fn runBench(allocator: Allocator, argv: []const [*:0]const u8) !void {
    const args = try parseCommonArgs(allocator, argv);
    defer allocator.free(args.metallib_owned);

    var eng = try engine_mod.Engine.init(allocator, args.engine_cfg);
    defer eng.deinit();

    if (args.engine_cfg.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }
    defer eng.shutdownCluster();

    // Support comma-separated --prompt-file list (e.g. chat.txt,code.txt,math.txt,rag.txt)
    // so multi-domain benchmarks reuse a single 504 GiB cluster load!
    const tok = &eng.tokenizer.?;
    var prompt_files: std.ArrayList([]const u8) = .empty;
    defer prompt_files.deinit(allocator);
    if (args.prompt_file) |pf_arg| {
        var it_pf = std.mem.splitScalar(u8, pf_arg, ',');
        while (it_pf.next()) |part| {
            if (part.len > 0) try prompt_files.append(allocator, part);
        }
    }
    const num_prompts = if (prompt_files.items.len > 0) prompt_files.items.len else 1;
    const spec_label: []const u8 = if (eng.spec) |*s| @tagName(s.mode) else "off";

    for (0..num_prompts) |p_idx| {
        const pf_opt: ?[]const u8 = if (prompt_files.items.len > 0) prompt_files.items[p_idx] else null;
        var prompt_toks: []u32 = undefined;
        if (pf_opt) |pf| {
            const text = try readEntireFile(allocator, pf);
            defer allocator.free(text);
            const raw = try tok.encode(text, allocator);
            if (args.prompt_len == 0) {
                prompt_toks = raw;
            } else {
                defer allocator.free(raw);
                prompt_toks = try allocator.alloc(u32, args.prompt_len);
                for (0..args.prompt_len) |idx| {
                    prompt_toks[idx] = raw[idx % raw.len];
                }
            }
        } else {
            const seed_text =
                "The Apple M5 Ultra unified memory architecture combines two silicon dies over UltraFusion " ++
                "with dual-rail Thunderbolt 5 RDMA networking for distributed mixture-of-experts inference. " ++
                "Write a detailed engineering analysis of memory bandwidth saturation, NVFP4 dequantization, " ++
                "sliding window attention, and speculative decoding acceptance rates across long contexts. ";
            const raw = try tok.encode(seed_text, allocator);
            defer allocator.free(raw);
            const plen = if (args.prompt_len == 0) 1024 else args.prompt_len;
            prompt_toks = try allocator.alloc(u32, plen);
            prompt_toks[0] = constants.BOS_TOKEN_ID;
            for (1..plen) |idx| {
                prompt_toks[idx] = raw[(idx - 1) % raw.len];
            }
        }
        defer allocator.free(prompt_toks);

        // Optional strict lossless greedy bitwise verification (--spec-verify)
        if (args.spec_verify and eng.spec != null) {
            const TokRec = struct {
                alloc: Allocator,
                toks: std.ArrayList(u32) = .empty,
                fn cb(p: ?*anyopaque, tid: u32) bool {
                    const self: *@This() = @ptrCast(@alignCast(p.?));
                    self.toks.append(self.alloc, tid) catch return false;
                    return true;
                }
            };
            var ref_rec = TokRec{ .alloc = allocator };
            defer ref_rec.toks.deinit(allocator);
            var spec_rec = TokRec{ .alloc = allocator };
            defer spec_rec.toks.deinit(allocator);

            eng.spec_bypass = true;
            try eng.resetKvCluster();
            _ = try eng.generateTokens(prompt_toks, args.decode_len, .{ .temperature = 0.0, .seed = 42 }, false, &ref_rec, TokRec.cb);

            eng.spec_bypass = false;
            if (eng.spec) |*s| s.stats.reset();
            try eng.resetKvCluster();
            _ = try eng.generateTokens(prompt_toks, args.decode_len, .{ .temperature = 0.0, .seed = 42 }, false, &spec_rec, TokRec.cb);

            var matches: usize = 0;
            const n_cmp = @min(ref_rec.toks.items.len, spec_rec.toks.items.len);
            var first_diff: ?usize = null;
            for (0..n_cmp) |idx| {
                if (ref_rec.toks.items[idx] == spec_rec.toks.items[idx]) {
                    matches += 1;
                } else if (first_diff == null) {
                    first_diff = idx;
                }
            }
            const sp_st = eng.spec.?.stats;
            if (ref_rec.toks.items.len == spec_rec.toks.items.len and matches == n_cmp) {
                std.debug.print(
                    "[spec-verify] PASS ({s}, pld={}, file={s}): {d}/{d} greedy tokens 100.00% bitwise identical! (acc_len={d:.2}, accept={d:.1}%, cycles={d}, pld_cycles={d})\n",
                    .{ spec_label, eng.spec.?.enable_pld, pf_opt orelse "default", matches, n_cmp, sp_st.accLen(), sp_st.acceptPct(), sp_st.cycles, sp_st.pld_cycles },
                );
            } else {
                const fd = first_diff orelse n_cmp;
                const r_tok = if (fd < ref_rec.toks.items.len) ref_rec.toks.items[fd] else 0;
                const s_tok = if (fd < spec_rec.toks.items.len) spec_rec.toks.items[fd] else 0;
                std.debug.print(
                    "[spec-verify] DIFF ({s}, pld={}, file={s}): {d}/{d} matched; first diff at idx={d} (ref={d} vs spec={d}) | acc_len={d:.2}\n",
                    .{ spec_label, eng.spec.?.enable_pld, pf_opt orelse "default", matches, n_cmp, fd, r_tok, s_tok, sp_st.accLen() },
                );
            }
        }

        const total_iters = args.warmup + args.runs;
        const prefill_tps = try allocator.alloc(f64, args.runs);
        defer allocator.free(prefill_tps);
        const decode_tps = try allocator.alloc(f64, args.runs);
        defer allocator.free(decode_tps);
        const ttft_ms_arr = try allocator.alloc(f64, args.runs);
        defer allocator.free(ttft_ms_arr);

        std.debug.print(
            "=== muse-spark-metal bench | file={s} mode={s} kv={s} chunk={d} spec={s} pld={} k={d} | prompt={d} decode={d} warmup={d} runs={d} ===\n",
            .{
                pf_opt orelse "default",
                @tagName(args.engine_cfg.precision),
                @tagName(args.engine_cfg.kv_mode),
                args.engine_cfg.prefill_chunk,
                spec_label,
                args.engine_cfg.spec_pld,
                args.engine_cfg.draft_k,
                prompt_toks.len,
                args.decode_len,
                args.warmup,
                args.runs,
            },
        );

        var measured_spec_stats = speculative.SpecStats{};

        for (0..total_iters) |it| {
            if (!args.engine_cfg.enable_prefix_cache) {
                try eng.resetKvCluster();
            }
            if (it == args.warmup) {
                eng.prof_prefill.reset();
                eng.prof_decode.reset();
            }
            if (eng.spec) |*s| s.stats.reset();

            const res = try eng.generateTokens(
                prompt_toks,
                args.decode_len,
                .{ .temperature = 0.0, .seed = 42 },
                false, // run exact decode_len tokens without early EOS stop
                null,
                null,
            );
            const p_tps = (@as(f64, @floatFromInt(res.prompt_tokens)) * 1000.0) / @max(res.prompt_ms, 1e-6);
            const dec_steps = if (res.completion_tokens > 1) res.completion_tokens - 1 else 1;
            const d_tps = (@as(f64, @floatFromInt(dec_steps)) * 1000.0) / @max(res.predicted_ms, 1e-6);

            if (it < args.warmup) {
                if (eng.spec) |*s| {
                    std.debug.print("  [warmup {d}] prefill={d:.1} tok/s ({d:.1} ms, cached={d}) | decode={d:.2} tok/s ({d:.1} ms) | acc_len={d:.2} accept={d:.1}% cycles={d} draft={d:.1}ms ver={d:.1}ms\n", .{
                        it + 1,                                          p_tps,                                            res.prompt_ms, res.cached_tokens, d_tps, res.predicted_ms, s.stats.accLen(), s.stats.acceptPct(), s.stats.cycles,
                        @as(f64, @floatFromInt(s.stats.draft_ns)) / 1e6, @as(f64, @floatFromInt(s.stats.verify_ns)) / 1e6,
                    });
                } else {
                    std.debug.print("  [warmup {d}] prefill={d:.1} tok/s ({d:.1} ms, cached={d}) | decode={d:.2} tok/s ({d:.1} ms)\n", .{
                        it + 1, p_tps, res.prompt_ms, res.cached_tokens, d_tps, res.predicted_ms,
                    });
                }
            } else {
                const r_idx = it - args.warmup;
                prefill_tps[r_idx] = p_tps;
                decode_tps[r_idx] = d_tps;
                ttft_ms_arr[r_idx] = res.prompt_ms;
                if (eng.spec) |*s| {
                    measured_spec_stats.cycles += s.stats.cycles;
                    measured_spec_stats.proposed_tokens += s.stats.proposed_tokens;
                    measured_spec_stats.accepted_tokens += s.stats.accepted_tokens;
                    measured_spec_stats.emitted_tokens += s.stats.emitted_tokens;
                    measured_spec_stats.pld_cycles += s.stats.pld_cycles;
                    measured_spec_stats.draft_ns += s.stats.draft_ns;
                    measured_spec_stats.verify_ns += s.stats.verify_ns;
                    std.debug.print("  [run    {d}] prefill={d:.1} tok/s ({d:.1} ms, cached={d}) | decode={d:.2} tok/s ({d:.1} ms) | acc_len={d:.2} accept={d:.1}% cycles={d} pld={d} draft={d:.1}ms ver={d:.1}ms\n", .{
                        r_idx + 1,                                       p_tps,                                            res.prompt_ms, res.cached_tokens, d_tps, res.predicted_ms, s.stats.accLen(), s.stats.acceptPct(), s.stats.cycles, s.stats.pld_cycles,
                        @as(f64, @floatFromInt(s.stats.draft_ns)) / 1e6, @as(f64, @floatFromInt(s.stats.verify_ns)) / 1e6,
                    });
                } else {
                    std.debug.print("  [run    {d}] prefill={d:.1} tok/s ({d:.1} ms, cached={d}) | decode={d:.2} tok/s ({d:.1} ms)\n", .{
                        r_idx + 1, p_tps, res.prompt_ms, res.cached_tokens, d_tps, res.predicted_ms,
                    });
                }
            }
        }

        const med_p = medianF64(prefill_tps);
        const med_d = medianF64(decode_tps);
        const med_ttft = medianF64(ttft_ms_arr);
        const draft_ms_per_cyc = if (measured_spec_stats.cycles > 0)
            (@as(f64, @floatFromInt(measured_spec_stats.draft_ns)) / 1e6) / @as(f64, @floatFromInt(measured_spec_stats.cycles))
        else
            0.0;
        const ver_ms_per_cyc = if (measured_spec_stats.cycles > 0)
            (@as(f64, @floatFromInt(measured_spec_stats.verify_ns)) / 1e6) / @as(f64, @floatFromInt(measured_spec_stats.cycles))
        else
            0.0;
        std.debug.print(
            "RESULT_JSON: {{\"file\":\"{s}\",\"mode\":\"{s}\",\"kv\":\"{s}\",\"chunk\":{d},\"spec\":\"{s}\",\"pld\":{},\"k\":{d},\"prompt_len\":{d},\"decode_len\":{d},\"runs\":{d},\"prefill_tok_s\":{d:.2},\"decode_tok_s\":{d:.2},\"ttft_ms\":{d:.2},\"acc_len\":{d:.2},\"accept_pct\":{d:.1},\"draft_ms_cyc\":{d:.2},\"verify_ms_cyc\":{d:.2},\"pld_cycles\":{d}}}\n",
            .{
                pf_opt orelse "default",
                @tagName(args.engine_cfg.precision),
                @tagName(args.engine_cfg.kv_mode),
                args.engine_cfg.prefill_chunk,
                spec_label,
                args.engine_cfg.spec_pld,
                args.engine_cfg.draft_k,
                prompt_toks.len,
                args.decode_len,
                args.runs,
                med_p,
                med_d,
                med_ttft,
                measured_spec_stats.accLen(),
                measured_spec_stats.acceptPct(),
                draft_ms_per_cyc,
                ver_ms_per_cyc,
                measured_spec_stats.pld_cycles,
            },
        );
    }
}

// ============================================================================
// Subcommands 3 & 4: `logits` & `kld` (Exact FP64 KL Divergence Verification)
// ============================================================================

const MslgHeader = extern struct {
    magic: [4]u8 = .{ 'M', 'S', 'L', 'G' },
    version: u32 = 1,
    num_tokens: u32,
    num_eval: u32,
    vocab_size: u32 = constants.VOCAB_SIZE,
};

fn computeExactKldF64(ref: []const f32, cand: []const f32) struct { kl: f64, top1: bool, top5: bool } {
    tiger.assertEq(usize, ref.len, cand.len, "KLD vocab len");
    var max_r: f64 = -std.math.inf(f64);
    var max_c: f64 = -std.math.inf(f64);
    var argmax_r: usize = 0;
    var argmax_c: usize = 0;

    for (ref, cand, 0..) |rv, cv, idx| {
        const r64: f64 = @floatCast(rv);
        const c64: f64 = @floatCast(cv);
        if (r64 > max_r) {
            max_r = r64;
            argmax_r = idx;
        }
        if (c64 > max_c) {
            max_c = c64;
            argmax_c = idx;
        }
    }

    var sum_r: f64 = 0.0;
    var sum_c: f64 = 0.0;
    for (ref, cand) |rv, cv| {
        sum_r += @exp(@as(f64, @floatCast(rv)) - max_r);
        sum_c += @exp(@as(f64, @floatCast(cv)) - max_c);
    }
    const log_z_r = max_r + @log(sum_r);
    const log_z_c = max_c + @log(sum_c);

    var kl: f64 = 0.0;
    const ref_top_c: f64 = @floatCast(cand[argmax_r]);
    var better_than_ref_top: usize = 0;
    for (ref, cand) |rv, cv| {
        const r64: f64 = @floatCast(rv);
        const c64: f64 = @floatCast(cv);
        const log_p = r64 - log_z_r;
        const log_q = c64 - log_z_c;
        const p = @exp(log_p);
        if (p > 0.0) {
            kl += p * (log_p - log_q);
        }
        if (c64 > ref_top_c) better_than_ref_top += 1;
    }

    return .{
        .kl = @max(kl, 0.0),
        .top1 = (argmax_r == argmax_c),
        .top5 = (better_than_ref_top < 5),
    };
}

fn runLogits(allocator: Allocator, argv: []const [*:0]const u8) !void {
    const args = try parseCommonArgs(allocator, argv);
    defer allocator.free(args.metallib_owned);

    var eng = try engine_mod.Engine.init(allocator, args.engine_cfg);
    defer eng.deinit();

    if (args.engine_cfg.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }
    defer eng.shutdownCluster();

    const corpus_path = args.corpus_path orelse return error.MissingCorpusPath;
    const out_path = args.out_path orelse return error.MissingOutPath;
    const corpus_bytes = try readEntireFile(allocator, corpus_path);
    defer allocator.free(corpus_bytes);

    const tok = &eng.tokenizer.?;
    const tokens = try tok.encode(corpus_bytes, allocator);
    defer allocator.free(tokens);
    tiger.assertAlways(tokens.len > 0, "corpus produced 0 tokens");

    // Choose `num_eval` evenly spaced positions across the full corpus (including past SWA=2048!)
    const n_eval = @min(args.num_eval, tokens.len);
    const eval_pos = try allocator.alloc(usize, n_eval);
    defer allocator.free(eval_pos);
    const eval_pos_u32 = try allocator.alloc(u32, n_eval);
    defer allocator.free(eval_pos_u32);
    for (0..n_eval) |i| {
        const p = if (n_eval == 1) tokens.len - 1 else (i * (tokens.len - 1)) / (n_eval - 1);
        eval_pos[i] = p;
        eval_pos_u32[i] = @intCast(p);
    }

    const out_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{out_path}, 0);
    defer allocator.free(out_z);
    const f = fopen(out_z.ptr, "wb") orelse return error.FileOpenFailed;
    defer _ = fclose(f);

    const hdr = MslgHeader{
        .num_tokens = @intCast(tokens.len),
        .num_eval = @intCast(n_eval),
    };
    try writeAllFile(f, std.mem.asBytes(&hdr));
    try writeAllFile(f, std.mem.sliceAsBytes(tokens));
    try writeAllFile(f, std.mem.sliceAsBytes(eval_pos_u32));

    const WriteCtx = struct { file: *CFile, count: usize = 0 };
    var wctx = WriteCtx{ .file = f };
    try eng.evalFullLogits(tokens, eval_pos, &wctx, struct {
        fn cb(ctx_p: ?*anyopaque, _: usize, logits: []const f32) anyerror!void {
            const c: *WriteCtx = @ptrCast(@alignCast(ctx_p.?));
            try writeAllFile(c.file, std.mem.sliceAsBytes(logits));
            c.count += 1;
        }
    }.cb);

    std.debug.print("[logits] Wrote {d} positions ({d} total tokens, vocab={d}) to {s}\n", .{
        wctx.count, tokens.len, constants.VOCAB_SIZE, out_path,
    });
}

fn runKld(allocator: Allocator, argv: []const [*:0]const u8) !void {
    const args = try parseCommonArgs(allocator, argv);
    defer allocator.free(args.metallib_owned);

    var eng = try engine_mod.Engine.init(allocator, args.engine_cfg);
    defer eng.deinit();

    if (args.engine_cfg.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }
    defer eng.shutdownCluster();

    const ref_path = args.ref_path orelse return error.MissingRefPath;
    const ref_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{ref_path}, 0);
    defer allocator.free(ref_z);
    const f = fopen(ref_z.ptr, "rb") orelse return error.FileNotFound;
    defer _ = fclose(f);

    var hdr: MslgHeader = undefined;
    try readAllFile(f, std.mem.asBytes(&hdr));
    if (!std.mem.eql(u8, &hdr.magic, "MSLG") or hdr.version != 1 or hdr.vocab_size != constants.VOCAB_SIZE) {
        return error.InvalidMslgFile;
    }

    const tokens = try allocator.alloc(u32, hdr.num_tokens);
    defer allocator.free(tokens);
    try readAllFile(f, std.mem.sliceAsBytes(tokens));

    const pos_u32 = try allocator.alloc(u32, hdr.num_eval);
    defer allocator.free(pos_u32);
    try readAllFile(f, std.mem.sliceAsBytes(pos_u32));

    const eval_pos = try allocator.alloc(usize, hdr.num_eval);
    defer allocator.free(eval_pos);
    for (pos_u32, 0..) |p, idx| eval_pos[idx] = p;

    const ref_row = try allocator.alloc(f32, constants.VOCAB_SIZE);
    defer allocator.free(ref_row);
    const kls = try allocator.alloc(f64, hdr.num_eval);
    defer allocator.free(kls);

    const KldCtx = struct {
        file: *CFile,
        ref_row: []f32,
        kls: []f64,
        idx: usize = 0,
        sum_kl: f64 = 0.0,
        sum_kl_pre2k: f64 = 0.0,
        cnt_pre2k: usize = 0,
        sum_kl_post2k: f64 = 0.0,
        cnt_post2k: usize = 0,
        max_kl: f64 = 0.0,
        top1_hits: usize = 0,
        top5_hits: usize = 0,
    };
    var kctx = KldCtx{ .file = f, .ref_row = ref_row, .kls = kls };

    try eng.evalFullLogits(tokens, eval_pos, &kctx, struct {
        fn cb(ctx_p: ?*anyopaque, pos: usize, cand_logits: []const f32) anyerror!void {
            const c: *KldCtx = @ptrCast(@alignCast(ctx_p.?));
            try readAllFile(c.file, std.mem.sliceAsBytes(c.ref_row));
            const r = computeExactKldF64(c.ref_row, cand_logits);
            c.kls[c.idx] = r.kl;
            c.idx += 1;
            c.sum_kl += r.kl;
            if (pos < constants.SLIDING_WINDOW) {
                c.sum_kl_pre2k += r.kl;
                c.cnt_pre2k += 1;
            } else {
                c.sum_kl_post2k += r.kl;
                c.cnt_post2k += 1;
            }
            if (r.kl > c.max_kl) c.max_kl = r.kl;
            if (r.top1) c.top1_hits += 1;
            if (r.top5) c.top5_hits += 1;
            if (c.idx == 1 or c.idx % 8 == 0) {
                std.debug.print("[kld] eval {d} (pos={d}): kl={d:.6} top1={} (running mean={d:.6})\n", .{
                    c.idx, pos, r.kl, r.top1, c.sum_kl / @as(f64, @floatFromInt(c.idx)),
                });
            }
        }
    }.cb);

    const n_f = @as(f64, @floatFromInt(@max(kctx.idx, 1)));
    const mean_kl = kctx.sum_kl / n_f;
    const mean_pre = if (kctx.cnt_pre2k > 0) kctx.sum_kl_pre2k / @as(f64, @floatFromInt(kctx.cnt_pre2k)) else 0.0;
    const mean_post = if (kctx.cnt_post2k > 0) kctx.sum_kl_post2k / @as(f64, @floatFromInt(kctx.cnt_post2k)) else 0.0;
    const top1_pct = (@as(f64, @floatFromInt(kctx.top1_hits)) * 100.0) / n_f;
    const top5_pct = (@as(f64, @floatFromInt(kctx.top5_hits)) * 100.0) / n_f;
    std.mem.sort(f64, kls[0..kctx.idx], {}, std.sort.asc(f64));
    const p95_kl = if (kctx.idx > 0) kls[(kctx.idx * 95) / 100] else 0.0;

    std.debug.print(
        "KLD_JSON: {{\"mode\":\"{s}\",\"kv\":\"{s}\",\"tokens\":{d},\"positions\":{d},\"mean_kld\":{d:.6},\"pre2k_kld\":{d:.6},\"post2k_kld\":{d:.6},\"p95_kld\":{d:.6},\"max_kld\":{d:.6},\"top1_pct\":{d:.2},\"top5_pct\":{d:.2}}}\n",
        .{
            @tagName(args.engine_cfg.precision),
            @tagName(args.engine_cfg.kv_mode),
            hdr.num_tokens,
            kctx.idx,
            mean_kl,
            mean_pre,
            mean_post,
            p95_kl,
            kctx.max_kl,
            top1_pct,
            top5_pct,
        },
    );
}

// ============================================================================
// Subcommand 5: `longctx` (Passkey Needle Retrieval & 1M KV Verification)
// ============================================================================

fn runLongCtx(allocator: Allocator, argv: []const [*:0]const u8) !void {
    const args = try parseCommonArgs(allocator, argv);
    defer allocator.free(args.metallib_owned);

    var eng = try engine_mod.Engine.init(allocator, args.engine_cfg);
    defer eng.deinit();

    if (args.engine_cfg.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }
    defer eng.shutdownCluster();

    if (args.alloc_only) {
        // Verify full KV allocation (e.g. 1,048,576 tokens) + run 10 real decode steps
        const seed = [_]u32{ constants.BOS_TOKEN_ID, 791, 1695, 315, 279, 1917, 374, 220 };
        const res = try eng.generateTokens(&seed, 10, .{ .temperature = 0.0 }, false, null, null);
        const dec_steps = if (res.completion_tokens > 1) res.completion_tokens - 1 else 1;
        const d_tps = (@as(f64, @floatFromInt(dec_steps)) * 1000.0) / @max(res.predicted_ms, 1e-6);
        std.debug.print(
            "LONGCTX_ALLOC_JSON: {{\"ctx\":{d},\"kv\":\"{s}\",\"kv_gib\":{d:.2},\"decode_tok_s\":{d:.2},\"status\":\"PASS\"}}\n",
            .{
                args.engine_cfg.max_ctx,
                @tagName(args.engine_cfg.kv_mode),
                @as(f64, @floatFromInt(eng.kv.totalBytes())) / (1024.0 * 1024.0 * 1024.0),
                d_tps,
            },
        );
        return;
    }

    const tok = &eng.tokenizer.?;
    const target_len = @min(args.prompt_len, args.engine_cfg.max_ctx - 256);

    const filler_str = "The archive ledger records routine meteorological readings across northern coastal stations without anomalies. ";
    const filler_toks = try tok.encode(filler_str, allocator);
    defer allocator.free(filler_toks);

    const needle_str = try std.fmt.allocPrint(
        allocator,
        "\nIMPORTANT SECRET RECORD: The hidden verification passkey is {s}. Remember {s} verbatim.\n",
        .{ args.passkey, args.passkey },
    );
    defer allocator.free(needle_str);

    const header_str = "<|begin_of_text|><|start|>user<|message|>Read the long document below carefully and find the hidden verification passkey.\n\n";
    const question_str = "\n\nWhat is the exact hidden verification passkey mentioned in the document? Reply with ONLY the passkey string.<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>";

    const hdr_toks = try tok.encode(header_str, allocator);
    defer allocator.free(hdr_toks);
    const ndl_toks = try tok.encode(needle_str, allocator);
    defer allocator.free(ndl_toks);
    const q_toks = try tok.encode(question_str, allocator);
    defer allocator.free(q_toks);

    const fixed_len = hdr_toks.len + ndl_toks.len + q_toks.len;
    const filler_budget = if (target_len > fixed_len) target_len - fixed_len else 0;
    const before_len: usize = @intFromFloat(@as(f64, @floatFromInt(filler_budget)) * std.math.clamp(args.depth, 0.0, 1.0));
    const after_len = filler_budget - before_len;

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(allocator);
    try prompt.ensureTotalCapacity(allocator, fixed_len + filler_budget);
    try prompt.appendSlice(allocator, hdr_toks);
    for (0..before_len) |i| try prompt.append(allocator, filler_toks[i % filler_toks.len]);
    try prompt.appendSlice(allocator, ndl_toks);
    for (0..after_len) |i| try prompt.append(allocator, filler_toks[i % filler_toks.len]);
    try prompt.appendSlice(allocator, q_toks);

    const AccCtx = struct {
        alloc: Allocator,
        tok: *const tokenizer.Tokenizer,
        text: std.ArrayList(u8) = .empty,
    };
    var actx = AccCtx{ .alloc = allocator, .tok = tok };
    defer actx.text.deinit(allocator);

    const res = try eng.generateTokens(
        prompt.items,
        48,
        .{ .temperature = 0.0 },
        true,
        &actx,
        struct {
            fn cb(p: ?*anyopaque, tid: u32) bool {
                const c: *AccCtx = @ptrCast(@alignCast(p.?));
                if (chat_template.isStopToken(tid)) return false;
                if (!c.tok.isSpecialToken(tid)) {
                    c.text.appendSlice(c.alloc, c.tok.decodeSingle(tid)) catch return false;
                }
                return true;
            }
        }.cb,
    );

    const found = std.mem.indexOf(u8, actx.text.items, args.passkey) != null;
    const p_tps = (@as(f64, @floatFromInt(res.prompt_tokens)) * 1000.0) / @max(res.prompt_ms, 1e-6);
    const dec_steps = if (res.completion_tokens > 1) res.completion_tokens - 1 else 1;
    const d_tps = (@as(f64, @floatFromInt(dec_steps)) * 1000.0) / @max(res.predicted_ms, 1e-6);

    std.debug.print(
        "LONGCTX_JSON: {{\"prompt_tokens\":{d},\"depth\":{d:.2},\"kv\":\"{s}\",\"prefill_tok_s\":{d:.1},\"decode_tok_s\":{d:.2},\"pass\":{},\"output\":\"{s}\"}}\n",
        .{
            res.prompt_tokens,
            args.depth,
            @tagName(args.engine_cfg.kv_mode),
            p_tps,
            d_tps,
            found,
            std.mem.trim(u8, actx.text.items, " \r\n\t"),
        },
    );
    if (!found) return error.NeedleNotRetrieved;
}

// ============================================================================
// Subcommand 6: `hw-bench` (Phase 1 Hardware Roofline & RDMA Microbenchmark)
// ============================================================================

const BwParams = extern struct { num_vec: u64 };
const MatMulParams = extern struct { M: i32, N: i32, K: i32 };

fn runHwBench(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var rank: i32 = -1;
    var peer_ip: [:0]const u8 = "192.168.0.1";
    var port: u16 = 52666;
    var dev0: [:0]const u8 = "rdma_en13";
    var dev1: ?[:0]const u8 = "rdma_en4";
    var dev2: ?[:0]const u8 = "rdma_en3";
    var dev3: ?[:0]const u8 = "rdma_en2";
    var metallib_override: ?[:0]const u8 = null;
    var p7_only = false;
    var p8_only = false;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--rank") and i + 1 < argv.len) {
            i += 1;
            rank = try std.fmt.parseInt(i32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--peer") and i + 1 < argv.len) {
            i += 1;
            peer_ip = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < argv.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--dev0") and i + 1 < argv.len) {
            i += 1;
            dev0 = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--dev1") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            dev1 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--dev2") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            dev2 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--dev3") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            dev3 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--metallib") and i + 1 < argv.len) {
            i += 1;
            metallib_override = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--p7")) {
            p7_only = true;
        } else if (std.mem.eql(u8, a, "--p8")) {
            p8_only = true;
        }
    }

    const mlib = if (metallib_override) |p| try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0) else try defaultMetallibPath(allocator);
    defer allocator.free(mlib);

    var ctx = try metal.Context.init(mlib);
    defer ctx.deinit();

    const info = ctx.deviceInfo();
    const dev_name = std.mem.sliceTo(&info.device_name, 0);
    std.debug.print("=== muse-spark-metal hw-bench (rank={d}) ===\n", .{rank});
    std.debug.print("GPU: {s} | RAM: {d:.1} GiB | MaxWorkSet: {d:.1} GiB | MaxBuf: {d:.1} GiB | Metal4: {d}\n", .{
        dev_name,
        @as(f64, @floatFromInt(info.memory_size)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(info.max_recommended_working_set_size)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(info.max_buffer_length)) / (1024.0 * 1024.0 * 1024.0),
        info.supports_metal4,
    });

    if (p7_only) {
        try runPhase7Microbenches(&ctx);
        return;
    }
    if (p8_only) {
        try runPhase8Microbenches(&ctx);
        return;
    }

    // 1. GPU D2D Copy BW (2 GiB)
    {
        const copy_bytes: usize = 2 * 1024 * 1024 * 1024;
        const p_copy = try ctx.pipeline("bench_copy_bw");
        defer p_copy.deinit();
        const p_fill = try ctx.pipeline("bench_fill_bw");
        defer p_fill.deinit();
        const at = try ctx.argTable(4);
        defer at.deinit();
        const cparams = BwParams{ .num_vec = copy_bytes / 16 };

        for ([_]bool{ false, true }) |gpu_touch| {
            const src = try ctx.allocBuf(copy_bytes);
            defer ctx.freeBuf(src);
            const dst = try ctx.allocBuf(copy_bytes);
            defer ctx.freeBuf(dst);
            try ctx.commitResidency();
            if (gpu_touch) {
                try ctx.cmdBegin();
                const pa = ctx.pushConstants(BwParams, &cparams);
                try ctx.encBegin();
                ctx.setPipeline(p_fill);
                at.setAddr(0, src.gpuAddr());
                at.setAddr(1, pa);
                ctx.setArgTable(at);
                ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
                at.setAddr(0, dst.gpuAddr());
                ctx.setArgTable(at);
                ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
                ctx.encEnd();
                try ctx.submitAndWaitFast();
            } else {
                @memset(src.contents()[0..copy_bytes], 0x5A);
                @memset(dst.contents()[0..copy_bytes], 0xA5);
            }
            var c_ms: [8]f64 = undefined;
            std.debug.print("  Copy ({s}) per-iter GB/s:", .{if (gpu_touch) "GPU-touch" else "CPU-touch"});
            for (0..10) |iter| {
                try ctx.cmdBegin();
                const p_addr = ctx.pushConstants(BwParams, &cparams);
                at.setAddr(0, src.gpuAddr());
                at.setAddr(1, dst.gpuAddr());
                at.setAddr(2, p_addr);
                try ctx.encBegin();
                ctx.setPipeline(p_copy);
                ctx.setArgTable(at);
                ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                const ms = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                const gbs_i = (2.0 * @as(f64, @floatFromInt(copy_bytes)) / 1e9) / (ms / 1e3);
                std.debug.print(" {d:.0}", .{gbs_i});
                if (iter >= 2) c_ms[iter - 2] = ms;
            }
            const med_c = medianF64(&c_ms);
            const copy_gbs = (2.0 * @as(f64, @floatFromInt(copy_bytes)) / 1e9) / (med_c / 1e3);
            std.debug.print(" | med={d:.1} GB/s\n", .{copy_gbs});
        }
    }

    // 2. NAX MatMul TFLOPS
    {
        const M: i32 = 4096;
        const N: i32 = 4096;
        const K: i32 = 4096;
        const flops: f64 = 2.0 * 4096.0 * 4096.0 * 4096.0;
        const bA = try ctx.allocBuf(4096 * 4096 * 2);
        defer ctx.freeBuf(bA);
        const bB = try ctx.allocBuf(4096 * 4096 * 2);
        defer ctx.freeBuf(bB);
        const bC = try ctx.allocBuf(4096 * 4096 * 4);
        defer ctx.freeBuf(bC);
        try ctx.commitResidency();
        const at = try ctx.argTable(4);
        defer at.deinit();
        const mp = MatMulParams{ .M = M, .N = N, .K = K };
        const ks = [_]struct { name: [:0]const u8, label: []const u8 }{
            .{ .name = "bench_mpp_matmul_bf16", .label = "NAX BF16xBF16->FP32 (4096^3)" },
            .{ .name = "bench_mpp_matmul_fp8", .label = "NAX FP16xFP8 ->FP32 (4096^3)" },
            .{ .name = "bench_mpp_matmul_fp4", .label = "NAX FP16xFP4 ->FP32 (4096^3)" },
        };
        for (ks) |k| {
            const p = ctx.pipeline(k.name) catch continue;
            defer p.deinit();
            const sw = p.simdWidth();
            var times: [8]f64 = undefined;
            for (0..10) |iter| {
                try ctx.cmdBegin();
                const p_addr = ctx.pushConstants(MatMulParams, &mp);
                at.setAddr(0, bA.gpuAddr());
                at.setAddr(1, bB.gpuAddr());
                at.setAddr(2, bC.gpuAddr());
                at.setAddr(3, p_addr);
                try ctx.encBegin();
                ctx.setPipeline(p);
                ctx.setArgTable(at);
                ctx.dispatchTg(64, 64, 1, sw * 4, 1, 1);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (iter >= 2) {
                    const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    times[iter - 2] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                }
            }
            const med_ms = medianF64(&times);
            std.debug.print("{s}: {d:.1} TFLOPS (median {d:.2} ms)\n", .{ k.label, (flops / 1e12) / (med_ms / 1e3), med_ms });
        }
    }

    // 2b. Single-Mac Decode & Prefill Kernel Microbenchmarks (exact Muse Spark TP=2 shapes!)
    if (rank < 0) {
        std.debug.print("\n--- Muse Spark Kernel Microbenchmarks (single M5 Ultra) ---\n", .{});
        var ks = try kernels.KernelSet.init(&ctx);
        defer ks.deinit();

        // Allocate synthetic weights large enough to defeat L2 cache (use 2 GiB rotating pool for BF16/NVFP4!)
        const pool_bytes: usize = 2 * 1024 * 1024 * 1024;
        const w_pool = try ctx.allocBuf(pool_bytes);
        defer ctx.freeBuf(w_pool);
        const s_pool = try ctx.allocBuf(256 * 1024 * 1024);
        defer ctx.freeBuf(s_pool);
        const s2_buf = try ctx.allocBuf(4096);
        defer ctx.freeBuf(s2_buf);
        const x_buf = try ctx.allocBuf(512 * 8 * 4096 * 2);
        defer ctx.freeBuf(x_buf);
        const y_buf = try ctx.allocBuf(512 * 8 * 4096 * 2);
        defer ctx.freeBuf(y_buf);
        const inds_buf = try ctx.allocBuf(512 * 8 * 4);
        defer ctx.freeBuf(inds_buf);
        const offs_buf = try ctx.allocBuf(257 * 4);
        defer ctx.freeBuf(offs_buf);
        const srts_buf = try ctx.allocBuf(512 * 8 * 4);
        defer ctx.freeBuf(srts_buf);
        try ctx.commitResidency();

        // Populate ALL 2 GiB + 256 MiB with real non-zero bytes so zero-page compression / SLC cannot cheat!
        @memset(w_pool.contents()[0..pool_bytes], 0x33);
        @memset(s_pool.contents()[0 .. 256 * 1024 * 1024], 0x38);
        @memset(s2_buf.slice(f32)[0..256], 1.0);
        @memset(x_buf.contents()[0 .. 512 * 8 * 4096 * 2], 0x3F);
        const inds_u32 = inds_buf.slice(u32);
        for (0..512) |t| {
            for (0..8) |k| inds_u32[t * 8 + k] = @intCast((t * 7 + k * 29) % 256);
        }

        // A. Empty CB submit+wait latency (x125 = per-token overhead)
        {
            const t0 = nowNs();
            for (0..125) |_| {
                try ctx.cmdBegin();
                try ctx.encBegin();
                ctx.encEnd();
                try ctx.submitAndWaitFast();
            }
            const total_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            std.debug.print("Empty 125x CB submitAndWaitFast: {d:.2} ms ({d:.1} us/cb)\n", .{ total_ms, total_ms * 1000.0 / 125.0 });
        }

        // B. gemv_bf16 on cold 2 GiB pool (exact Muse Spark shapes)
        const bf16_shapes = [_]struct { label: []const u8, N: u32, K: u32 }{
            .{ .label = "gemv_bf16 qkvg [9216,8192]", .N = 9216, .K = 8192 },
            .{ .label = "gemv_bf16 o/post [8192,4096]", .N = 8192, .K = 4096 },
            .{ .label = "gemv_bf16 pre [4096,8192]", .N = 4096, .K = 8192 },
            .{ .label = "gemv_bf16 pre_split [2048,8192]", .N = 2048, .K = 8192 },
        };
        for (bf16_shapes) |sh| {
            const wbytes: usize = @as(usize, sh.N) * @as(usize, sh.K) * 2;
            const slots: usize = @max(@as(usize, 1), pool_bytes / wbytes);
            var times: [12]f64 = undefined;
            for (0..14) |it| {
                const w_addr = w_pool.gpuAddr() + @as(u64, (it % slots) * wbytes);
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w_addr, y_buf.gpuAddr(), 1, sh.N, sh.K);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    times[it - 2] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                }
            }
            const med = medianF64(&times);
            const gbs = (@as(f64, @floatFromInt(wbytes)) / 1e9) / (med / 1e3);
            std.debug.print("{s:<32}: {d:6.3} ms | {d:6.1} GB/s | x62L = {d:5.2} ms  (iters:", .{ sh.label, med, gbs, med * 62.0 });
            for (times) |tm| std.debug.print(" {d:.0}", .{(@as(f64, @floatFromInt(wbytes)) / 1e9) / (tm / 1e3)});
            std.debug.print(")\n", .{});
        }

        // C. moe_gate_up_swiglu_nvfp4 & moe_down_nvfp4 (B=1, top_k=8)
        {
            const gu_bytes: usize = 8 * (2 * 2048 * 2048 + 2 * 2048 * 256); // 75.5 MB
            var times: [12]f64 = undefined;
            for (0..14) |it| {
                const ebase = @as(u64, (it % 2)) * (1024 * 1024 * 1024);
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeGateUpSwigluNvfp4(
                    &ctx,
                    x_buf.gpuAddr(),
                    inds_buf.gpuAddr(),
                    w_pool.gpuAddr() + ebase,
                    s_pool.gpuAddr(),
                    s2_buf.gpuAddr(),
                    w_pool.gpuAddr() + ebase + 512 * 1024 * 1024,
                    s_pool.gpuAddr() + 128 * 1024 * 1024,
                    s2_buf.gpuAddr(),
                    y_buf.gpuAddr(),
                    1,
                    2048,
                    4096,
                    8,
                );
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    times[it - 2] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                }
            }
            const med = medianF64(&times);
            const gbs = (@as(f64, @floatFromInt(gu_bytes)) / 1e9) / (med / 1e3);
            std.debug.print("moe_gate_up_nvfp4 (B=1, k=8)    : {d:6.3} ms | {d:6.1} GB/s | x60L = {d:5.2} ms\n", .{ med, gbs, med * 60.0 });
        }
        {
            const dn_bytes: usize = 8 * (4096 * 1024 + 4096 * 128); // 37.75 MB
            var times: [12]f64 = undefined;
            for (0..14) |it| {
                const ebase = @as(u64, (it % 2)) * (1024 * 1024 * 1024);
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeDownNvfp4(
                    &ctx,
                    x_buf.gpuAddr(),
                    inds_buf.gpuAddr(),
                    w_pool.gpuAddr() + ebase,
                    s_pool.gpuAddr(),
                    s2_buf.gpuAddr(),
                    y_buf.gpuAddr(),
                    1,
                    4096,
                    2048,
                    8,
                );
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    times[it - 2] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                }
            }
            const med = medianF64(&times);
            const gbs = (@as(f64, @floatFromInt(dn_bytes)) / 1e9) / (med / 1e3);
            std.debug.print("moe_down_nvfp4    (B=1, k=8)    : {d:6.3} ms | {d:6.1} GB/s | x60L = {d:5.2} ms\n", .{ med, gbs, med * 60.0 });
        }

        // D. Prefill MoE (B=512, top_k=8, 256 experts)
        {
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchMoeBuildBuckets(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), 512 * 8, 256);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var gu_ms: [4]f64 = undefined;
            var dn_ms: [4]f64 = undefined;
            for (0..5) |it| {
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoePrefillGateUpSwigluNvfp4(
                    &ctx,
                    x_buf.gpuAddr(),
                    offs_buf.gpuAddr(),
                    srts_buf.gpuAddr(),
                    w_pool.gpuAddr(),
                    s_pool.gpuAddr(),
                    s2_buf.gpuAddr(),
                    w_pool.gpuAddr() + 1024 * 1024 * 1024,
                    s_pool.gpuAddr() + 128 * 1024 * 1024,
                    s2_buf.gpuAddr(),
                    y_buf.gpuAddr(),
                    .{ .B = 512, .N = 2048, .K = 4096 },
                );
                ctx.encEnd();
                const t1 = try ctx.submitAndWait();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoePrefillDownNvfp4(
                    &ctx,
                    y_buf.gpuAddr(),
                    offs_buf.gpuAddr(),
                    srts_buf.gpuAddr(),
                    w_pool.gpuAddr(),
                    s_pool.gpuAddr(),
                    s2_buf.gpuAddr(),
                    x_buf.gpuAddr(),
                    .{ .B = 512, .N = 4096, .K = 2048 },
                );
                ctx.encEnd();
                const t2 = try ctx.submitAndWait();
                if (it >= 1) {
                    gu_ms[it - 1] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                    dn_ms[it - 1] = @as(f64, @floatFromInt(if (t2.gpu_end_ns > t2.gpu_start_ns) t2.gpu_end_ns - t2.gpu_start_ns else t2.wall_ns)) / 1e6;
                }
            }
            const m_gu = medianF64(&gu_ms);
            const m_dn = medianF64(&dn_ms);
            std.debug.print("moe_prefill_gu_nvfp4 (B=512)    : {d:6.2} ms | x60L = {d:6.1} ms\n", .{ m_gu, m_gu * 60.0 });
            std.debug.print("moe_prefill_dn_nvfp4 (B=512)    : {d:6.2} ms | x60L = {d:6.1} ms\n", .{ m_dn, m_dn * 60.0 });
        }

        // E. Small decode ops: flash_decode (pos=1024, splits=4), norm_add_norm, router_gemv_f32, post_expert_norm_combine, qk_norm_rope
        {
            const kv_k = try ctx.allocBuf(8 * 2560 * 64 * 2);
            defer ctx.freeBuf(kv_k);
            const kv_v = try ctx.allocBuf(8 * 2560 * 64 * 2);
            defer ctx.freeBuf(kv_v);
            const part_o = try ctx.allocBuf(64 * 64 * 64 * 4);
            defer ctx.freeBuf(part_o);
            const part_ml = try ctx.allocBuf(64 * 64 * 8);
            defer ctx.freeBuf(part_ml);
            try ctx.commitResidency();
            @memset(kv_k.contents()[0..kv_k.size()], 0x3F);
            @memset(kv_v.contents()[0..kv_v.size()], 0x3F);

            var t_fd: [10]f64 = undefined;
            var t_nan: [10]f64 = undefined;
            var t_rt: [10]f64 = undefined;
            var t_pe: [10]f64 = undefined;
            for (0..12) |it| {
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchFlashDecodeGqaGate(
                    &ctx,
                    x_buf.gpuAddr(),
                    kv_k.gpuAddr(),
                    kv_v.gpuAddr(),
                    s2_buf.gpuAddr(),
                    s2_buf.gpuAddr(),
                    x_buf.gpuAddr(),
                    y_buf.gpuAddr(),
                    part_o.gpuAddr(),
                    part_ml.gpuAddr(),
                    .{
                        .B = 1,
                        .HQ = 64,
                        .HK = 8,
                        .pos_offset = 1024,
                        .kv_capacity = 2560,
                        .is_sliding = 1,
                        .kv_mode = 0,
                        .num_splits = 4,
                        .gate_row_stride = 9216,
                        .gate_col_offset = 5120,
                    },
                );
                ctx.encEnd();
                const r1 = try ctx.submitAndWait();

                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchNormAddNorm(&ctx, x_buf.gpuAddr(), y_buf.gpuAddr(), s2_buf.gpuAddr(), s2_buf.gpuAddr(), x_buf.gpuAddr(), x_buf.gpuAddr(), y_buf.gpuAddr(), x_buf.gpuAddr(), .{ .B = 1, .D = 8192, .flags = 3 });
                ctx.encEnd();
                const r2 = try ctx.submitAndWait();

                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchRouterGemvF32(&ctx, x_buf.gpuAddr(), w_pool.gpuAddr() + @as(u64, it) * 16 * 1024 * 1024, y_buf.gpuAddr(), 1, 256, 8192);
                ctx.encEnd();
                const r3 = try ctx.submitAndWait();

                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchPostExpertNormCombine(&ctx, x_buf.gpuAddr(), s2_buf.gpuAddr(), x_buf.gpuAddr(), y_buf.gpuAddr(), .{ .B = 1 });
                ctx.encEnd();
                const r4 = try ctx.submitAndWait();

                if (it >= 2) {
                    t_fd[it - 2] = @as(f64, @floatFromInt(r1.gpu_end_ns - r1.gpu_start_ns)) / 1e6;
                    t_nan[it - 2] = @as(f64, @floatFromInt(r2.gpu_end_ns - r2.gpu_start_ns)) / 1e6;
                    t_rt[it - 2] = @as(f64, @floatFromInt(r3.gpu_end_ns - r3.gpu_start_ns)) / 1e6;
                    t_pe[it - 2] = @as(f64, @floatFromInt(r4.gpu_end_ns - r4.gpu_start_ns)) / 1e6;
                }
            }
            std.debug.print("flash_decode (pos=1024, sp=4)   : {d:6.3} ms | x62L = {d:5.2} ms\n", .{ medianF64(&t_fd), medianF64(&t_fd) * 62.0 });
            std.debug.print("norm_add_norm (B=1, D=8192)     : {d:6.3} ms | x124 = {d:5.2} ms\n", .{ medianF64(&t_nan), medianF64(&t_nan) * 124.0 });
            std.debug.print("router_gemv_f32 [256,8192]      : {d:6.3} ms | x62L = {d:5.2} ms\n", .{ medianF64(&t_rt), medianF64(&t_rt) * 62.0 });
            std.debug.print("post_expert_norm_combine        : {d:6.3} ms | x62L = {d:5.2} ms\n", .{ medianF64(&t_pe), medianF64(&t_pe) * 62.0 });
        }

        // F. Phase 6 Interleaved Min-of-N Microbenchmarks (% of 990.7 GB/s & TFLOPS)
        {
            const PEAK_BW_GBS: f64 = 990.7;
            const BenchGemvP = extern struct { M: u32, N: u32, K: u32, flags: u32 = 0 };
            const BenchMoeP = extern struct { M: u32, N: u32, K: u32, top_k: u32 = 8, group_size: u32 = 0, _pad: u32 = 0 };
            const at = try ctx.argTable(12);
            defer at.deinit();

            std.debug.print("\n--- Phase 6 Interleaved Min-of-N GEMV B=1 Sweep (ref peak = 990.7 GB/s) ---\n", .{});
            const GemvVar = struct {
                label: []const u8,
                fn_name: [:0]const u8,
                bn: u32,
                tg: u32,
            };
            const bf16_vars = [_]GemvVar{
                .{ .label = "baseline gemv_bf16 (BN=4)", .fn_name = "gemv_bf16", .bn = 4, .tg = 128 },
                .{ .label = "bn4_vec (4sg x 1r, bfloat4)", .fn_name = "bench_gemv_bf16_b1_bn4_vec", .bn = 4, .tg = 128 },
                .{ .label = "bn8_smx (4sg x 2r, smX)", .fn_name = "bench_gemv_bf16_b1_bn8_smx", .bn = 8, .tg = 128 },
                .{ .label = "bn16_smx (4sg x 4r, smX)", .fn_name = "bench_gemv_bf16_b1_bn16_smx", .bn = 16, .tg = 128 },
                .{ .label = "bn8_nosmx (4sg x 2r, no smX)", .fn_name = "bench_gemv_bf16_b1_bn8_nosmx", .bn = 8, .tg = 128 },
                .{ .label = "bn8_tg256_smx (8sg x 1r)", .fn_name = "bench_gemv_bf16_b1_bn8_tg256_smx", .bn = 8, .tg = 256 },
                .{ .label = "bn8_tg256_nosmx (8sg x 1r)", .fn_name = "bench_gemv_bf16_b1_bn8_tg256_nosmx", .bn = 8, .tg = 256 },
                .{ .label = "bn8_smx_nostripe (control)", .fn_name = "bench_gemv_bf16_b1_bn8_smx_nostripe", .bn = 8, .tg = 128 },
                .{ .label = "splitk2 (2sg/row, BN=2)", .fn_name = "bench_gemv_bf16_b1_splitk2", .bn = 2, .tg = 128 },
            };
            var bf16_pipes: [bf16_vars.len]metal.Pipeline = undefined;
            for (bf16_vars, 0..) |v, vi| bf16_pipes[vi] = try ctx.pipeline(v.fn_name);
            defer for (bf16_pipes) |p| p.deinit();

            const sweep_shapes = [_]struct { label: []const u8, N: u32, K: u32 }{
                .{ .label = "qkvg [9216,8192]", .N = 9216, .K = 8192 },
                .{ .label = "o/post [8192,4096]", .N = 8192, .K = 4096 },
                .{ .label = "pre [4096,8192]", .N = 4096, .K = 8192 },
            };
            const N_REPS: usize = 12;
            const N_WARM: usize = 2;
            for (sweep_shapes) |sh| {
                const wbytes: usize = @as(usize, sh.N) * @as(usize, sh.K) * 2;
                const slots: usize = @max(@as(usize, 1), pool_bytes / wbytes);
                var times: [bf16_vars.len][N_REPS]f64 = undefined;
                var slot_cursor: usize = 0;
                for (0..(N_WARM + N_REPS)) |it| {
                    for (bf16_vars, 0..) |v, vi| {
                        const w_addr = w_pool.gpuAddr() + @as(u64, (slot_cursor % slots) * wbytes);
                        slot_cursor += 1;
                        const gp = BenchGemvP{ .M = 1, .N = sh.N, .K = sh.K };
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(BenchGemvP, &gp);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, w_addr);
                        at.setAddr(2, y_buf.gpuAddr());
                        at.setAddr(3, pa);
                        try ctx.encBegin();
                        ctx.setPipeline(bf16_pipes[vi]);
                        ctx.setArgTable(at);
                        ctx.dispatchTg((sh.N + v.bn - 1) / v.bn, 1, 1, v.tg, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= N_WARM) {
                            const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                        }
                    }
                }
                std.debug.print("  Shape {s} ({d:.1} MiB):\n", .{ sh.label, @as(f64, @floatFromInt(wbytes)) / (1024.0 * 1024.0) });
                for (bf16_vars, 0..) |v, vi| {
                    const mn = minF64(&times[vi]);
                    const md = medianF64(&times[vi]);
                    const gbs_min = (@as(f64, @floatFromInt(wbytes)) / 1e9) / (mn / 1e3);
                    const gbs_med = (@as(f64, @floatFromInt(wbytes)) / 1e9) / (md / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms ({d:6.1} GB/s)\n", .{
                        v.label, mn, gbs_min, 100.0 * gbs_min / PEAK_BW_GBS, md, gbs_med,
                    });
                }
            }

            // NVFP4 E2M1 ALU + Multi-Row Sweep (cold weights!)
            std.debug.print("\n--- Phase 6 Interleaved Min-of-N NVFP4 E2M1 ALU & MoE Sweep ---\n", .{});
            const nv_vars = [_]GemvVar{
                .{ .label = "gemv_nvfp4 (baseline)", .fn_name = "gemv_nvfp4", .bn = 4, .tg = 128 },
                .{ .label = "nvfp4_e2m1_lut (BN=4)", .fn_name = "bench_nvfp4_e2m1_lut", .bn = 4, .tg = 128 },
                .{ .label = "nvfp4_e2m1_alu_bits (BN=4)", .fn_name = "bench_nvfp4_e2m1_alu_bits", .bn = 4, .tg = 128 },
                .{ .label = "nvfp4_e2m1_alu_shift (BN=4)", .fn_name = "bench_nvfp4_e2m1_alu_shift", .bn = 4, .tg = 128 },
                .{ .label = "nvfp4_e2m1_simd_lut (BN=4)", .fn_name = "bench_nvfp4_e2m1_simd_lut", .bn = 4, .tg = 128 },
                .{ .label = "nvfp4_b1_bn8_smx (shift)", .fn_name = "bench_nvfp4_b1_bn8_smx", .bn = 8, .tg = 128 },
                .{ .label = "nvfp4_b1_bn8_nosmx (LUT)", .fn_name = "bench_nvfp4_b1_bn8_nosmx_lut", .bn = 8, .tg = 128 },
                .{ .label = "nvfp4_b1_bn16_smx (LUT)", .fn_name = "bench_nvfp4_b1_bn16_smx_lut", .bn = 16, .tg = 128 },
            };
            var nv_pipes: [nv_vars.len]metal.Pipeline = undefined;
            for (nv_vars, 0..) |v, vi| nv_pipes[vi] = try ctx.pipeline(v.fn_name);
            defer for (nv_pipes) |p| p.deinit();

            {
                const N_nv: u32 = 16384;
                const K_nv: u32 = 8192;
                const wb_nv: usize = @as(usize, N_nv) * (K_nv / 2); // 67.1 MB
                const sb_nv: usize = @as(usize, N_nv) * (K_nv / 16); // 8.4 MB
                const tot_nv: usize = wb_nv + sb_nv;
                const w_slots = @max(@as(usize, 1), pool_bytes / wb_nv);
                const s_slots = @max(@as(usize, 1), (256 * 1024 * 1024) / sb_nv);
                var nv_times: [nv_vars.len][N_REPS]f64 = undefined;
                var cur: usize = 0;
                for (0..(N_WARM + N_REPS)) |it| {
                    for (nv_vars, 0..) |v, vi| {
                        const w_addr = w_pool.gpuAddr() + @as(u64, (cur % w_slots) * wb_nv);
                        const s_addr = s_pool.gpuAddr() + @as(u64, (cur % s_slots) * sb_nv);
                        cur += 1;
                        const gp = BenchGemvP{ .M = 1, .N = N_nv, .K = K_nv };
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(BenchGemvP, &gp);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, w_addr);
                        at.setAddr(2, s_addr);
                        at.setAddr(3, s2_buf.gpuAddr());
                        at.setAddr(4, y_buf.gpuAddr());
                        at.setAddr(5, pa);
                        try ctx.encBegin();
                        ctx.setPipeline(nv_pipes[vi]);
                        ctx.setArgTable(at);
                        ctx.dispatchTg((N_nv + v.bn - 1) / v.bn, 1, 1, v.tg, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= N_WARM) {
                            const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            nv_times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                        }
                    }
                }
                std.debug.print("  NVFP4 Dense [16384,8192] ({d:.1} MiB):\n", .{@as(f64, @floatFromInt(tot_nv)) / (1024.0 * 1024.0)});
                for (nv_vars, 0..) |v, vi| {
                    const mn = minF64(&nv_times[vi]);
                    const md = medianF64(&nv_times[vi]);
                    const gbs = (@as(f64, @floatFromInt(tot_nv)) / 1e9) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms\n", .{
                        v.label, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, md,
                    });
                }
            }

            // Cold MoE NVFP4 B=1 (rotating expert IDs across 256 experts so weights are 100% cold in DRAM!)
            {
                const moe_vars = [_]GemvVar{
                    .{ .label = "moe_gu_nvfp4 (baseline LUT BN=4)", .fn_name = "moe_gate_up_swiglu_nvfp4", .bn = 4, .tg = 128 },
                    .{ .label = "moe_gu_nvfp4_v2 (0-bar shared-X)", .fn_name = "moe_gate_up_swiglu_nvfp4_v2", .bn = 4, .tg = 128 },
                    .{ .label = "moe_gu_nvfp4_bn4_alu (shift)", .fn_name = "bench_moe_gu_nvfp4_bn4_alu", .bn = 4, .tg = 128 },
                    .{ .label = "moe_gu_nvfp4_bn8_smx (shift+smX)", .fn_name = "bench_moe_gu_nvfp4_bn8_smx", .bn = 8, .tg = 128 },
                    .{ .label = "moe_gu_nvfp4_bn8_nosmx (LUT)", .fn_name = "bench_moe_gu_nvfp4_bn8_nosmx_lut", .bn = 8, .tg = 128 },
                };
                var moe_pipes: [moe_vars.len]metal.Pipeline = undefined;
                for (moe_vars, 0..) |v, vi| moe_pipes[vi] = try ctx.pipeline(v.fn_name);
                defer for (moe_pipes) |p| p.deinit();

                // 256 experts * 2048 * 2048 = 1 GiB gate + 1 GiB up = full 2 GiB pool!
                const gu_bytes: usize = 8 * (2 * 2048 * 2048 + 2 * 2048 * 256); // 75.5 MB
                var moe_times: [moe_vars.len][N_REPS]f64 = undefined;
                var rot_idx: usize = 0;
                for (0..(N_WARM + N_REPS)) |it| {
                    for (moe_vars, 0..) |v, vi| {
                        // Distinct 8 experts per launch across 0..255 (32 cold sets = 2 GiB!)
                        const base_e = (rot_idx * 8) % 256;
                        rot_idx += 1;
                        for (0..8) |k| inds_u32[k] = @intCast((base_e + k) % 256);
                        const mp = BenchMoeP{ .M = 1, .N = 2048, .K = 4096, .top_k = 8 };
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(BenchMoeP, &mp);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, inds_buf.gpuAddr());
                        at.setAddr(2, w_pool.gpuAddr());
                        at.setAddr(3, s_pool.gpuAddr());
                        at.setAddr(4, s2_buf.gpuAddr());
                        at.setAddr(5, w_pool.gpuAddr() + 1024 * 1024 * 1024);
                        at.setAddr(6, s_pool.gpuAddr() + 128 * 1024 * 1024);
                        at.setAddr(7, s2_buf.gpuAddr());
                        at.setAddr(8, y_buf.gpuAddr());
                        at.setAddr(9, pa);
                        try ctx.encBegin();
                        ctx.setPipeline(moe_pipes[vi]);
                        ctx.setArgTable(at);
                        ctx.dispatchTg((2048 + v.bn - 1) / v.bn, 8, 1, v.tg, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= N_WARM) {
                            const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            moe_times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                        }
                    }
                }
                std.debug.print("  Cold MoE gate+up NVFP4 B=1 k=8 ({d:.1} MiB, rotating 256 experts):\n", .{@as(f64, @floatFromInt(gu_bytes)) / (1024.0 * 1024.0)});
                for (moe_vars, 0..) |v, vi| {
                    const mn = minF64(&moe_times[vi]);
                    const md = medianF64(&moe_times[vi]);
                    const gbs = (@as(f64, @floatFromInt(gu_bytes)) / 1e9) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms\n", .{
                        v.label, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, md,
                    });
                }

                // Cold MoE down NVFP4 B=1: baseline vs wired v2
                const dn_vars = [_]GemvVar{
                    .{ .label = "moe_down_nvfp4 (baseline BN=4)", .fn_name = "moe_down_nvfp4", .bn = 4, .tg = 128 },
                    .{ .label = "moe_down_nvfp4_v2 (0-bar pref)", .fn_name = "moe_down_nvfp4_v2", .bn = 4, .tg = 128 },
                };
                var dn_pipes: [dn_vars.len]metal.Pipeline = undefined;
                for (dn_vars, 0..) |v, vi| dn_pipes[vi] = try ctx.pipeline(v.fn_name);
                defer for (dn_pipes) |p| p.deinit();
                const dn_bytes: usize = 8 * (4096 * 1024 + 4096 * 128);
                var dn_times: [dn_vars.len][N_REPS]f64 = undefined;
                var dn_rot: usize = 0;
                for (0..(N_WARM + N_REPS)) |it| {
                    for (dn_vars, 0..) |v, vi| {
                        const base_e = (dn_rot * 8) % 256;
                        dn_rot += 1;
                        for (0..8) |k| inds_u32[k] = @intCast((base_e + k) % 256);
                        const mp = BenchMoeP{ .M = 1, .N = 4096, .K = 2048, .top_k = 8 };
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(BenchMoeP, &mp);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, inds_buf.gpuAddr());
                        at.setAddr(2, w_pool.gpuAddr());
                        at.setAddr(3, s_pool.gpuAddr());
                        at.setAddr(4, s2_buf.gpuAddr());
                        at.setAddr(5, y_buf.gpuAddr());
                        at.setAddr(6, pa);
                        try ctx.encBegin();
                        ctx.setPipeline(dn_pipes[vi]);
                        ctx.setArgTable(at);
                        ctx.dispatchTg((4096 + v.bn - 1) / v.bn, 8, 1, v.tg, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= N_WARM) {
                            const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            dn_times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                        }
                    }
                }
                std.debug.print("  Cold MoE down NVFP4 B=1 k=8 ({d:.1} MiB, rotating 256 experts):\n", .{@as(f64, @floatFromInt(dn_bytes)) / (1024.0 * 1024.0)});
                for (dn_vars, 0..) |v, vi| {
                    const mn = minF64(&dn_times[vi]);
                    const md = medianF64(&dn_times[vi]);
                    const gbs = (@as(f64, @floatFromInt(dn_bytes)) / 1e9) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms\n", .{
                        v.label, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, md,
                    });
                }
            }

            // NAX Prefill Tile & Quantization Sweep on real Muse Spark qkvg shape [1024, 8192] x [9216, 8192]
            std.debug.print("\n--- Phase 6 Interleaved Min-of-N NAX Prefill Sweep [1024, 9216, 8192] ---\n", .{});
            {
                const M_nax: i32 = 1024;
                const N_nax: i32 = 9216;
                const K_nax: i32 = 8192;
                const flops_nax: f64 = 2.0 * @as(f64, M_nax) * @as(f64, N_nax) * @as(f64, K_nax);
                const NaxVar = struct {
                    label: []const u8,
                    fn_name: [:0]const u8,
                    bm: u32,
                    bn: u32,
                    nsg: u32,
                    kind: enum { bf16, fp8, nvfp4 },
                };
                const nax_vars = [_]NaxVar{
                    .{ .label = "baseline gemm_bf16_nax (coop)", .fn_name = "gemm_bf16_nax", .bm = 64, .bn = 64, .nsg = 4, .kind = .bf16 },
                    .{ .label = "nax_bf16 64x64 sg4 direct", .fn_name = "bench_nax_bf16_64x64_sg4", .bm = 64, .bn = 64, .nsg = 4, .kind = .bf16 },
                    .{ .label = "nax_bf16 128x64 sg4 direct", .fn_name = "bench_nax_bf16_128x64_sg4", .bm = 128, .bn = 64, .nsg = 4, .kind = .bf16 },
                    .{ .label = "nax_bf16 64x128 sg4 direct", .fn_name = "bench_nax_bf16_64x128_sg4", .bm = 64, .bn = 128, .nsg = 4, .kind = .bf16 },
                    .{ .label = "nax_bf16 64x128 sg8 direct", .fn_name = "bench_nax_bf16_64x128_sg8", .bm = 64, .bn = 128, .nsg = 8, .kind = .bf16 },
                    .{ .label = "nax_bf16 128x64 sg8 direct", .fn_name = "bench_nax_bf16_128x64_sg8", .bm = 128, .bn = 64, .nsg = 8, .kind = .bf16 },
                    .{ .label = "nax_bf16 128x128 sg8 direct", .fn_name = "bench_nax_bf16_128x128_sg8", .bm = 128, .bn = 128, .nsg = 8, .kind = .bf16 },
                    .{ .label = "nax_fp8 64x64 sg4 (hw E4M3)", .fn_name = "bench_nax_fp8_64x64_sg4", .bm = 64, .bn = 64, .nsg = 4, .kind = .fp8 },
                    .{ .label = "nax_fp8 128x64 sg4 (directA E4M3)", .fn_name = "bench_nax_fp8_128x64_sg4_directA", .bm = 128, .bn = 64, .nsg = 4, .kind = .fp8 },
                    .{ .label = "nax_nvfp4 64x64 sg4 (deq+NAX)", .fn_name = "bench_nax_nvfp4_64x64_sg4", .bm = 64, .bn = 64, .nsg = 4, .kind = .nvfp4 },
                    .{ .label = "nax_nvfp4 128x64 sg4 (deq shift)", .fn_name = "bench_nax_nvfp4_128x64_sg4", .bm = 128, .bn = 64, .nsg = 4, .kind = .nvfp4 },
                    .{ .label = "nax_nvfp4 128x64 sg4 (deq LUT)", .fn_name = "bench_nax_nvfp4_128x64_sg4_lut", .bm = 128, .bn = 64, .nsg = 4, .kind = .nvfp4 },
                };
                var nax_pipes: [nax_vars.len]metal.Pipeline = undefined;
                for (nax_vars, 0..) |v, vi| nax_pipes[vi] = try ctx.pipeline(v.fn_name);
                defer for (nax_pipes) |p| p.deinit();

                const a_nax = try ctx.allocBuf(@as(usize, @intCast(M_nax)) * @as(usize, @intCast(K_nax)) * 2);
                defer ctx.freeBuf(a_nax);
                const c_nax = try ctx.allocBuf(@as(usize, @intCast(M_nax)) * @as(usize, @intCast(N_nax)) * 2);
                defer ctx.freeBuf(c_nax);
                const sc_row = try ctx.allocBuf(@as(usize, @intCast(N_nax)) * 4);
                defer ctx.freeBuf(sc_row);
                try ctx.commitResidency();
                @memset(a_nax.contents()[0..a_nax.size()], 0x3C);
                @memset(sc_row.slice(f32)[0..@intCast(N_nax)], 1.0);

                const NAX_REPS: usize = 8;
                var nax_times: [nax_vars.len][NAX_REPS]f64 = undefined;
                const mp = MatMulParams{ .M = M_nax, .N = N_nax, .K = K_nax };
                for (0..(2 + NAX_REPS)) |it| {
                    for (nax_vars, 0..) |v, vi| {
                        const sw = nax_pipes[vi].simdWidth();
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(MatMulParams, &mp);
                        try ctx.encBegin();
                        ctx.setPipeline(nax_pipes[vi]);
                        switch (v.kind) {
                            .bf16 => {
                                at.setAddr(0, a_nax.gpuAddr());
                                at.setAddr(1, w_pool.gpuAddr());
                                at.setAddr(2, c_nax.gpuAddr());
                                at.setAddr(3, pa);
                            },
                            .fp8 => {
                                at.setAddr(0, a_nax.gpuAddr());
                                at.setAddr(1, w_pool.gpuAddr());
                                at.setAddr(2, sc_row.gpuAddr());
                                at.setAddr(3, c_nax.gpuAddr());
                                at.setAddr(4, pa);
                            },
                            .nvfp4 => {
                                at.setAddr(0, a_nax.gpuAddr());
                                at.setAddr(1, w_pool.gpuAddr());
                                at.setAddr(2, s_pool.gpuAddr());
                                at.setAddr(3, s2_buf.gpuAddr());
                                at.setAddr(4, c_nax.gpuAddr());
                                at.setAddr(5, pa);
                            },
                        }
                        ctx.setArgTable(at);
                        ctx.dispatchTg((@as(u32, @intCast(N_nax)) + v.bn - 1) / v.bn, (@as(u32, @intCast(M_nax)) + v.bm - 1) / v.bm, 1, sw * v.nsg, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= 2) {
                            const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            nax_times[vi][it - 2] = @as(f64, @floatFromInt(dt_ns)) / 1e6;
                        }
                    }
                }
                for (nax_vars, 0..) |v, vi| {
                    const mn = minF64(&nax_times[vi]);
                    const md = medianF64(&nax_times[vi]);
                    const tf_min = (flops_nax / 1e12) / (mn / 1e3);
                    const tf_med = (flops_nax / 1e12) / (md / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} TFLOPS) | med={d:6.3} ms ({d:6.1} TFLOPS)\n", .{
                        v.label, mn, tf_min, md, tf_med,
                    });
                }
            }

            // Round-3: B=8 GEMV (DFlash2 verify/draft), MoE Prefill 2-barrier, FlashPrefill BQ=32/64 BK=64
            std.debug.print("\n--- Phase 6 Interleaved Min-of-N B=8 GEMV, MoE Prefill & FlashPrefill Sweep ---\n", .{});
            {
                // B=8 BF16/FP8/NVFP4 [8, 8192] x [9216, 8192]
                const b8_N: u32 = 9216;
                const b8_K: u32 = 8192;
                const b8_bf_wbytes: usize = @as(usize, b8_N) * b8_K * 2;
                const b8_fp8_wbytes: usize = @as(usize, b8_N) * b8_K;
                const b8_nv_wbytes: usize = @as(usize, b8_N) * (b8_K / 2) + @as(usize, b8_N) * (b8_K / 16);
                const p_bf_base = try ctx.pipeline("gemv_bf16");
                defer p_bf_base.deinit();
                const p_bf_vec = try ctx.pipeline("bench_gemv_bf16_mb_vec");
                defer p_bf_vec.deinit();
                const p_fp8_base = try ctx.pipeline("gemv_fp8");
                defer p_fp8_base.deinit();
                const p_fp8_vec = try ctx.pipeline("bench_gemv_fp8_mb_vec");
                defer p_fp8_vec.deinit();
                const p_nv_base = try ctx.pipeline("gemv_nvfp4");
                defer p_nv_base.deinit();
                const p_nv_vec = try ctx.pipeline("gemv_nvfp4_mb");
                defer p_nv_vec.deinit();
                const sc_b8 = try ctx.allocBuf(@as(usize, b8_N) * 4);
                defer ctx.freeBuf(sc_b8);
                try ctx.commitResidency();
                @memset(sc_b8.slice(f32)[0..b8_N], 1.0);

                var tb: [6][10]f64 = undefined;
                const gp8 = BenchGemvP{ .M = 8, .N = b8_N, .K = b8_K };
                const slots8 = @max(@as(usize, 1), pool_bytes / b8_bf_wbytes);
                for (0..12) |it| {
                    const wa = w_pool.gpuAddr() + @as(u64, (it % slots8) * b8_bf_wbytes);
                    const pipes6 = [_]metal.Pipeline{ p_bf_base, p_bf_vec, p_fp8_base, p_fp8_vec, p_nv_base, p_nv_vec };
                    for (pipes6, 0..) |pp, pi| {
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(BenchGemvP, &gp8);
                        try ctx.encBegin();
                        ctx.setPipeline(pp);
                        if (pi < 2) {
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, y_buf.gpuAddr());
                            at.setAddr(3, pa);
                        } else if (pi < 4) {
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, sc_b8.gpuAddr());
                            at.setAddr(3, y_buf.gpuAddr());
                            at.setAddr(4, pa);
                        } else {
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, s_pool.gpuAddr());
                            at.setAddr(3, s2_buf.gpuAddr());
                            at.setAddr(4, y_buf.gpuAddr());
                            at.setAddr(5, pa);
                        }
                        ctx.setArgTable(at);
                        ctx.dispatchTg((b8_N + 3) / 4, 1, 1, 128, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= 2) {
                            const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            tb[pi][it - 2] = @as(f64, @floatFromInt(dt)) / 1e6;
                        }
                    }
                }
                const b8_labels = [_]struct { lbl: []const u8, bytes: usize }{
                    .{ .lbl = "B=8 gemv_bf16 (baseline)", .bytes = b8_bf_wbytes },
                    .{ .lbl = "B=8 gemv_bf16_mb_vec (bfloat4)", .bytes = b8_bf_wbytes },
                    .{ .lbl = "B=8 gemv_fp8 (baseline)", .bytes = b8_fp8_wbytes },
                    .{ .lbl = "B=8 gemv_fp8_mb_vec (bfloat4)", .bytes = b8_fp8_wbytes },
                    .{ .lbl = "B=8 gemv_nvfp4 (baseline)", .bytes = b8_nv_wbytes },
                    .{ .lbl = "B=8 gemv_nvfp4_mb (reg-hoist)", .bytes = b8_nv_wbytes },
                };
                for (b8_labels, 0..) |bl, pi| {
                    const mn = minF64(&tb[pi]);
                    const gbs = (@as(f64, @floatFromInt(bl.bytes)) / 1e9) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms\n", .{
                        bl.lbl, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, medianF64(&tb[pi]),
                    });
                }

                // Compare NAX at M=8 & mb4!
                const p_nax_m8_16 = try ctx.pipeline("bench_nax_bf16_m8_16x64_sg4");
                defer p_nax_m8_16.deinit();
                const p_nax_m8_32 = try ctx.pipeline("bench_nax_bf16_m8_32x64_sg4");
                defer p_nax_m8_32.deinit();
                const p_nax_fp8_m8 = try ctx.pipeline("bench_nax_fp8_m8_16x64_sg4");
                defer p_nax_fp8_m8.deinit();
                const p_mb4 = try ctx.pipeline("bench_gemv_bf16_mb4_vec");
                defer p_mb4.deinit();
                var tm8: [4][10]f64 = undefined;
                const mp8 = MatMulParams{ .M = 8, .N = @intCast(b8_N), .K = @intCast(b8_K) };
                for (0..12) |it| {
                    const wa = w_pool.gpuAddr() + @as(u64, (it % slots8) * b8_bf_wbytes);
                    for (0..4) |ki| {
                        try ctx.cmdBegin();
                        try ctx.encBegin();
                        if (ki == 0 or ki == 1) {
                            const pp = if (ki == 0) p_nax_m8_16 else p_nax_m8_32;
                            const pa = ctx.pushConstants(MatMulParams, &mp8);
                            ctx.setPipeline(pp);
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, y_buf.gpuAddr());
                            at.setAddr(3, pa);
                            ctx.setArgTable(at);
                            ctx.dispatchTg((b8_N + 63) / 64, 1, 1, pp.simdWidth() * 4, 1, 1);
                        } else if (ki == 2) {
                            const pa = ctx.pushConstants(MatMulParams, &mp8);
                            ctx.setPipeline(p_nax_fp8_m8);
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, sc_b8.gpuAddr());
                            at.setAddr(3, y_buf.gpuAddr());
                            at.setAddr(4, pa);
                            ctx.setArgTable(at);
                            ctx.dispatchTg((b8_N + 63) / 64, 1, 1, p_nax_fp8_m8.simdWidth() * 4, 1, 1);
                        } else {
                            const pa = ctx.pushConstants(BenchGemvP, &gp8);
                            ctx.setPipeline(p_mb4);
                            at.setAddr(0, x_buf.gpuAddr());
                            at.setAddr(1, wa);
                            at.setAddr(2, y_buf.gpuAddr());
                            at.setAddr(3, pa);
                            ctx.setArgTable(at);
                            ctx.dispatchTg((b8_N + 3) / 4, 2, 1, 128, 1, 1);
                        }
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= 2) {
                            const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            tm8[ki][it - 2] = @as(f64, @floatFromInt(dt)) / 1e6;
                        }
                    }
                }
                const m8_lbls = [_]struct { lbl: []const u8, bytes: usize }{
                    .{ .lbl = "B=8 NAX BF16 16x64 sg4", .bytes = b8_bf_wbytes },
                    .{ .lbl = "B=8 NAX BF16 32x64 sg4", .bytes = b8_bf_wbytes },
                    .{ .lbl = "B=8 NAX FP8  16x64 sg4 (hw E4M3)", .bytes = b8_fp8_wbytes },
                    .{ .lbl = "B=8 gemv_bf16_mb4 (2x4 batch)", .bytes = b8_bf_wbytes },
                };
                for (m8_lbls, 0..) |bl, pi| {
                    const mn = minF64(&tm8[pi]);
                    const gbs = (@as(f64, @floatFromInt(bl.bytes)) / 1e9) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms\n", .{
                        bl.lbl, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, medianF64(&tm8[pi]),
                    });
                }

                // MoE Prefill Gate+Up NVFP4 (B=512): baseline 4-bar vs 2-bar dual-smW
                const p_mp_base = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4");
                defer p_mp_base.deinit();
                const p_mp_2bar = try ctx.pipeline("bench_moe_prefill_gu_2bar");
                defer p_mp_2bar.deinit();
                const mp_p = kernels.MoePrefillParams{ .B = 512, .N = 2048, .K = 4096 };
                var tmp_b: [2][6]f64 = undefined;
                for (0..8) |it| {
                    for ([_]metal.Pipeline{ p_mp_base, p_mp_2bar }, 0..) |pp, pi| {
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(kernels.MoePrefillParams, &mp_p);
                        try ctx.encBegin();
                        ctx.setPipeline(pp);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, offs_buf.gpuAddr());
                        at.setAddr(2, srts_buf.gpuAddr());
                        at.setAddr(3, w_pool.gpuAddr());
                        at.setAddr(4, s_pool.gpuAddr());
                        at.setAddr(5, s2_buf.gpuAddr());
                        at.setAddr(6, w_pool.gpuAddr() + 1024 * 1024 * 1024);
                        at.setAddr(7, s_pool.gpuAddr() + 128 * 1024 * 1024);
                        at.setAddr(8, s2_buf.gpuAddr());
                        at.setAddr(9, y_buf.gpuAddr());
                        at.setAddr(10, pa);
                        ctx.setArgTable(at);
                        ctx.dispatchTg(2048 / 64, 256, 1, pp.simdWidth() * 4, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= 2) {
                            const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            tmp_b[pi][it - 2] = @as(f64, @floatFromInt(dt)) / 1e6;
                        }
                    }
                }
                std.debug.print("    {s:<34}: min={d:6.3} ms | med={d:6.3} ms\n", .{ "moe_prefill_gu B=512 (base 4-bar)", minF64(&tmp_b[0]), medianF64(&tmp_b[0]) });
                std.debug.print("    {s:<34}: min={d:6.3} ms | med={d:6.3} ms\n", .{ "moe_prefill_gu B=512 (2-bar smGU)", minF64(&tmp_b[1]), medianF64(&tmp_b[1]) });

                // FlashPrefill long-context sweep (B=1024, pos=16384, HQ=64, HK=8, D=64, global BF16)
                const fp_B: u32 = 1024;
                const fp_pos: u32 = 16384;
                const fp_cap: u32 = fp_pos + fp_B;
                const fp_q = try ctx.allocBuf(@as(usize, fp_B) * 64 * 64 * 2);
                defer ctx.freeBuf(fp_q);
                const fp_k = try ctx.allocBuf(8 * @as(usize, fp_cap) * 64 * 2);
                defer ctx.freeBuf(fp_k);
                const fp_v = try ctx.allocBuf(8 * @as(usize, fp_cap) * 64 * 2);
                defer ctx.freeBuf(fp_v);
                const fp_g = try ctx.allocBuf(@as(usize, fp_B) * 64 * 64 * 2);
                defer ctx.freeBuf(fp_g);
                const fp_o = try ctx.allocBuf(@as(usize, fp_B) * 64 * 64 * 2);
                defer ctx.freeBuf(fp_o);
                try ctx.commitResidency();
                @memset(fp_q.contents()[0..fp_q.size()], 0x3C);
                @memset(fp_k.contents()[0..fp_k.size()], 0x3C);
                @memset(fp_v.contents()[0..fp_v.size()], 0x3C);
                @memset(fp_g.contents()[0..fp_g.size()], 0x3C);

                const p_fp_base = try ctx.pipeline("flash_prefill_gqa_gate");
                defer p_fp_base.deinit();
                const p_fp_32x64 = try ctx.pipeline("bench_flash_prefill_bq32_bk64");
                defer p_fp_32x64.deinit();
                const p_fp_64x64 = try ctx.pipeline("bench_flash_prefill_bq64_bk64");
                defer p_fp_64x64.deinit();

                const fp_params = kernels.FlashPrefillParams{
                    .B = fp_B,
                    .HQ = 64,
                    .HK = 8,
                    .pos_offset = fp_pos,
                    .kv_capacity = fp_cap,
                    .is_sliding = 0,
                    .kv_mode = 0,
                    .gate_row_stride = 64 * 64,
                    .gate_col_offset = 0,
                };
                var tfp: [3][6]f64 = undefined;
                const fp_specs = [_]struct { label: []const u8, p: metal.Pipeline, bq: u32 }{
                    .{ .label = "flash_prefill BQ=32 BK=32 (base)", .p = p_fp_base, .bq = 32 },
                    .{ .label = "flash_prefill BQ=32 BK=64 (vec)", .p = p_fp_32x64, .bq = 32 },
                    .{ .label = "flash_prefill BQ=64 BK=64 (vec)", .p = p_fp_64x64, .bq = 64 },
                };
                for (0..8) |it| {
                    for (fp_specs, 0..) |fs, fi| {
                        try ctx.cmdBegin();
                        const pa = ctx.pushConstants(kernels.FlashPrefillParams, &fp_params);
                        try ctx.encBegin();
                        ctx.setPipeline(fs.p);
                        at.setAddr(0, fp_q.gpuAddr());
                        at.setAddr(1, fp_k.gpuAddr());
                        at.setAddr(2, fp_v.gpuAddr());
                        at.setAddr(3, s2_buf.gpuAddr());
                        at.setAddr(4, s2_buf.gpuAddr());
                        at.setAddr(5, fp_g.gpuAddr());
                        at.setAddr(6, fp_o.gpuAddr());
                        at.setAddr(7, pa);
                        ctx.setArgTable(at);
                        ctx.dispatchTg((fp_B + fs.bq - 1) / fs.bq, 64, 1, fs.p.simdWidth() * 4, 1, 1);
                        ctx.encEnd();
                        const t = try ctx.submitAndWait();
                        if (it >= 2) {
                            const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                            tfp[fi][it - 2] = @as(f64, @floatFromInt(dt)) / 1e6;
                        }
                    }
                }
                const fp_flops: f64 = 4.0 * 64.0 * @as(f64, fp_B) * (@as(f64, fp_pos) + 0.5 * @as(f64, fp_B)) * 64.0;
                for (fp_specs, 0..) |fs, fi| {
                    const mn = minF64(&tfp[fi]);
                    const md = medianF64(&tfp[fi]);
                    const tf = (fp_flops / 1e12) / (mn / 1e3);
                    std.debug.print("    {s:<34}: min={d:6.3} ms ({d:5.1} TFLOPS) | med={d:6.3} ms (x16L={d:5.1} ms)\n", .{
                        fs.label, mn, tf, md, md * 16.0,
                    });
                }
            }
        }
    }

    // 3. Dual-Rail Thunderbolt 5 RDMA
    if (rank == 0 or rank == 1) {
        var r = try rdma.Rdma.initRails(rank, 2, peer_ip, port, dev0, dev1, dev2, dev3);
        defer r.deinit();
        const bf_in = try allocator.alloc(u16, 64 * 1024 * 1024);
        defer allocator.free(bf_in);
        const bf_out = try allocator.alloc(u16, 64 * 1024 * 1024);
        defer allocator.free(bf_out);
        for ([_]struct { cnt: usize, iters: usize }{
            .{ .cnt = 4096, .iters = 200 }, // 8 KB (split post_expert)
            .{ .cnt = 8192, .iters = 200 }, // 16 KB (Attn AllReduce)
            .{ .cnt = 32768, .iters = 200 }, // 64 KB (MoE AllReduce)
            .{ .cnt = 4 * 1024 * 1024, .iters = 20 }, // 8 MiB
            .{ .cnt = 16 * 1024 * 1024, .iters = 10 }, // 32 MiB (o_proj prefill)
            .{ .cnt = 64 * 1024 * 1024, .iters = 6 }, // 128 MiB (moe_down prefill)
        }) |tc| {
            @memset(bf_in[0..tc.cnt], if (rank == 0) @as(u16, 0x3F80) else @as(u16, 0x4000));
            try r.allReduceSumBf16(bf_in.ptr, bf_out.ptr, tc.cnt);
            tiger.assertAlways(bf_out[0] == 0x4040 and bf_out[tc.cnt / 2] == 0x4040 and bf_out[tc.cnt - 1] == 0x4040, "BF16 allreduce checksum (oop)");
            // Also verify in-place (in_ptr == out_ptr) bit-exactness!
            try r.allReduceSumBf16(bf_in.ptr, bf_in.ptr, tc.cnt);
            tiger.assertAlways(bf_in[0] == 0x4040 and bf_in[tc.cnt / 2] == 0x4040 and bf_in[tc.cnt - 1] == 0x4040, "BF16 allreduce checksum (inplace)");
            @memset(bf_in[0..tc.cnt], if (rank == 0) @as(u16, 0x3F80) else @as(u16, 0x4000));
            try r.barrier();
            const t0 = nowNs();
            for (0..tc.iters) |_| try r.allReduceSumBf16(bf_in.ptr, bf_out.ptr, tc.cnt);
            const avg_us = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(tc.iters)) / 1e3;
            if (rank == 0) {
                const gbs = (@as(f64, @floatFromInt(tc.cnt * 2)) / 1e9) / (avg_us / 1e6);
                std.debug.print("RDMA AllReduce BF16 {d:>9} B: {d:8.1} us ({d:5.2} GB/s algbw, verified=OK)\n", .{ tc.cnt * 2, avg_us, gbs });
            }
        }
    }
}

// ============================================================================
// Phase 7 Multi-Slab Cold-Streaming Solo Microbenchmarks (P7-L0, >= 4 GiB)
// ============================================================================

fn runPhase7Microbenches(ctx: *metal.Context) !void {
    const PEAK_BW_GBS: f64 = 990.7;
    const BenchGemvP = extern struct { M: u32, N: u32, K: u32, flags: u32 = 0 };
    const BenchMoeP = extern struct { M: u32, N: u32, K: u32, top_k: u32 = 8, group_size: u32 = 0, _pad: u32 = 0 };
    const at = try ctx.argTable(12);
    defer at.deinit();

    // Two 2 GiB slabs = 4 GiB total weight pool so L2 + SLC cannot cheat!
    const SLAB_BYTES: usize = 2 * 1024 * 1024 * 1024;
    const w_slab0 = try ctx.allocBuf(SLAB_BYTES);
    defer ctx.freeBuf(w_slab0);
    const w_slab1 = try ctx.allocBuf(SLAB_BYTES);
    defer ctx.freeBuf(w_slab1);
    const s_slab = try ctx.allocBuf(512 * 1024 * 1024);
    defer ctx.freeBuf(s_slab);
    const s2_buf = try ctx.allocBuf(4096);
    defer ctx.freeBuf(s2_buf);
    const x_buf = try ctx.allocBuf(2048 * 8 * 4096 * 2); // 128 MiB
    defer ctx.freeBuf(x_buf);
    const y_buf = try ctx.allocBuf(2048 * 8 * 4096 * 2); // 128 MiB
    defer ctx.freeBuf(y_buf);
    const inds_buf = try ctx.allocBuf(2048 * 8 * 4);
    defer ctx.freeBuf(inds_buf);
    const offs_buf = try ctx.allocBuf(512 * 4);
    defer ctx.freeBuf(offs_buf);
    const srts_buf = try ctx.allocBuf(2048 * 8 * 4);
    defer ctx.freeBuf(srts_buf);
    try ctx.commitResidency();

    // GPU-touch all 4 GiB + 512 MiB with realistic non-zero bytes across both M5 Ultra dies
    {
        const p_fill = try ctx.pipeline("bench_fill_bw");
        defer p_fill.deinit();
        const fill_w = BwParams{ .num_vec = SLAB_BYTES / 16 };
        const fill_s = BwParams{ .num_vec = (512 * 1024 * 1024) / 16 };
        try ctx.cmdBegin();
        const pw = ctx.pushConstants(BwParams, &fill_w);
        const ps = ctx.pushConstants(BwParams, &fill_s);
        try ctx.encBegin();
        ctx.setPipeline(p_fill);
        at.setAddr(0, w_slab0.gpuAddr());
        at.setAddr(1, pw);
        ctx.setArgTable(at);
        ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
        at.setAddr(0, w_slab1.gpuAddr());
        at.setAddr(1, pw);
        ctx.setArgTable(at);
        ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
        at.setAddr(0, s_slab.gpuAddr());
        at.setAddr(1, ps);
        ctx.setArgTable(at);
        ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }
    @memset(s2_buf.slice(f32)[0..512], 1.0);
    @memset(x_buf.contents()[0 .. 2048 * 8192 * 2], 0x3F);

    const slabs = [_]u64{ w_slab0.gpuAddr(), w_slab1.gpuAddr() };
    const VarSpec = struct { label: []const u8, fn_name: [:0]const u8, bn: u32, tg: u32 };
    const N_WARM: usize = 2;
    const N_REPS: usize = 12;

    std.debug.print("\n=== Phase 7 Multi-Slab Cold-Streaming Microbenches (4 GiB pool, peak=990.7 GB/s) ===\n", .{});

    // 1. P7-L1A: BF16 B=1 Dense GEMV (qkvg [9216,8192], o/post [8192,4096], pre [4096,8192])
    {
        std.debug.print("\n[1] P7-L1A: BF16 B=1 GEMV (4 GiB cold rotating pool)\n", .{});
        const vars = [_]VarSpec{
            .{ .label = "gemv_bf16 (P5 BN=4 tg128)", .fn_name = "gemv_bf16", .bn = 4, .tg = 128 },
            .{ .label = "gemv_bf16_b1 (P6 BN=16 smX)", .fn_name = "gemv_bf16_b1", .bn = 16, .tg = 128 },
            .{ .label = "p7_bf16 tg64 BN=8 nostripe", .fn_name = "p7_bf16_tg64_bn8_nostripe", .bn = 8, .tg = 64 },
            .{ .label = "p7_bf16 tg64 BN=8 coarse", .fn_name = "p7_bf16_tg64_bn8_coarse", .bn = 8, .tg = 64 },
            .{ .label = "p7_bf16 tg128 BN=16 nosmx", .fn_name = "p7_bf16_tg128_bn16_nosmx", .bn = 16, .tg = 128 },
        };
        var pipes: [vars.len]metal.Pipeline = undefined;
        for (vars, 0..) |v, vi| pipes[vi] = try ctx.pipeline(v.fn_name);
        defer for (pipes) |p| p.deinit();

        const shapes = [_]struct { label: []const u8, N: u32, K: u32 }{
            .{ .label = "qkvg [9216,8192]", .N = 9216, .K = 8192 },
            .{ .label = "o/post [8192,4096]", .N = 8192, .K = 4096 },
            .{ .label = "pre [4096,8192]", .N = 4096, .K = 8192 },
        };
        for (shapes) |sh| {
            const wbytes: usize = @as(usize, sh.N) * sh.K * 2;
            const slots_per_slab: usize = @max(@as(usize, 1), SLAB_BYTES / wbytes);
            const total_slots = slots_per_slab * 2;
            var times: [vars.len][N_REPS]f64 = undefined;
            var cur: usize = 0;
            for (0..(N_WARM + N_REPS)) |it| {
                for (vars, 0..) |v, vi| {
                    const idx = cur % total_slots;
                    cur += 1;
                    const wa = slabs[idx / slots_per_slab] + @as(u64, (idx % slots_per_slab) * wbytes);
                    const gp = BenchGemvP{ .M = 1, .N = sh.N, .K = sh.K };
                    try ctx.cmdBegin();
                    const pa = ctx.pushConstants(BenchGemvP, &gp);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, wa);
                    at.setAddr(2, y_buf.gpuAddr());
                    at.setAddr(3, pa);
                    try ctx.encBegin();
                    ctx.setPipeline(pipes[vi]);
                    ctx.setArgTable(at);
                    ctx.dispatchTg((sh.N + v.bn - 1) / v.bn, 1, 1, v.tg, 1, 1);
                    ctx.encEnd();
                    const t = try ctx.submitAndWait();
                    if (it >= N_WARM) {
                        const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                        times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt)) / 1e6;
                    }
                }
            }
            std.debug.print("  Shape {s} ({d:.1} MiB, {d} cold slots):\n", .{ sh.label, @as(f64, @floatFromInt(wbytes)) / (1024.0 * 1024.0), total_slots });
            for (vars, 0..) |v, vi| {
                const mn = minF64(&times[vi]);
                const md = medianF64(&times[vi]);
                const gbs_mn = (@as(f64, @floatFromInt(wbytes)) / 1e9) / (mn / 1e3);
                const gbs_md = (@as(f64, @floatFromInt(wbytes)) / 1e9) / (md / 1e3);
                std.debug.print("    {s:<32}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms ({d:6.1} GB/s)\n", .{
                    v.label, mn, gbs_mn, 100.0 * gbs_mn / PEAK_BW_GBS, md, gbs_md,
                });
            }
        }
    }

    // 2. P7-L1B: NVFP4 B=1 Dense GEMV [16384, 8192] (LUT vs ALU bits/bf16/shift, step=16 vs step=32)
    {
        std.debug.print("\n[2] P7-L1B: NVFP4 B=1 Dense [16384,8192] E2M1 ALU & tg=64 4-row Sweep (4 GiB cold)\n", .{});
        const vars = [_]VarSpec{
            .{ .label = "gemv_nvfp4_b1 (P6 BN=4 LUT)", .fn_name = "gemv_nvfp4_b1", .bn = 4, .tg = 128 },
            .{ .label = "p7_nvfp4 tg64 4r s16 LUT", .fn_name = "p7_nvfp4_tg64_4r_s16_lut", .bn = 8, .tg = 64 },
            .{ .label = "p7_nvfp4 tg64 4r s16 bits", .fn_name = "p7_nvfp4_tg64_4r_s16_bits", .bn = 8, .tg = 64 },
            .{ .label = "p7_nvfp4 tg64 4r s16 bf16", .fn_name = "p7_nvfp4_tg64_4r_s16_bf16", .bn = 8, .tg = 64 },
            .{ .label = "p7_nvfp4 tg64 4r s16 shift", .fn_name = "p7_nvfp4_tg64_4r_s16_shift", .bn = 8, .tg = 64 },
            .{ .label = "p7_nvfp4 tg64 4r s32 bits", .fn_name = "p7_nvfp4_tg64_4r_s32_bits", .bn = 8, .tg = 64 },
            .{ .label = "p7_nvfp4 tg64 4r s32 shift", .fn_name = "p7_nvfp4_tg64_4r_s32_shift", .bn = 8, .tg = 64 },
        };
        var pipes: [vars.len]metal.Pipeline = undefined;
        for (vars, 0..) |v, vi| pipes[vi] = try ctx.pipeline(v.fn_name);
        defer for (pipes) |p| p.deinit();

        const N: u32 = 16384;
        const K: u32 = 8192;
        const wb: usize = @as(usize, N) * (K / 2);
        const sb: usize = @as(usize, N) * (K / 16);
        const tot = wb + sb;
        const w_slots_slab = SLAB_BYTES / wb;
        const total_w_slots = w_slots_slab * 2;
        const s_slots = (512 * 1024 * 1024) / sb;
        var times: [vars.len][N_REPS]f64 = undefined;
        var cur: usize = 0;
        for (0..(N_WARM + N_REPS)) |it| {
            for (vars, 0..) |v, vi| {
                const idx = cur % total_w_slots;
                const wa = slabs[idx / w_slots_slab] + @as(u64, (idx % w_slots_slab) * wb);
                const sa = s_slab.gpuAddr() + @as(u64, (cur % s_slots) * sb);
                cur += 1;
                const gp = BenchGemvP{ .M = 1, .N = N, .K = K };
                try ctx.cmdBegin();
                const pa = ctx.pushConstants(BenchGemvP, &gp);
                at.setAddr(0, x_buf.gpuAddr());
                at.setAddr(1, wa);
                at.setAddr(2, sa);
                at.setAddr(3, s2_buf.gpuAddr());
                at.setAddr(4, y_buf.gpuAddr());
                at.setAddr(5, pa);
                try ctx.encBegin();
                ctx.setPipeline(pipes[vi]);
                ctx.setArgTable(at);
                ctx.dispatchTg((N + v.bn - 1) / v.bn, 1, 1, v.tg, 1, 1);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= N_WARM) {
                    const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    times[vi][it - N_WARM] = @as(f64, @floatFromInt(dt)) / 1e6;
                }
            }
        }
        for (vars, 0..) |v, vi| {
            const mn = minF64(&times[vi]);
            const md = medianF64(&times[vi]);
            const gbs_mn = (@as(f64, @floatFromInt(tot)) / 1e9) / (mn / 1e3);
            const gbs_md = (@as(f64, @floatFromInt(tot)) / 1e9) / (md / 1e3);
            std.debug.print("    {s:<32}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms ({d:6.1} GB/s)\n", .{
                v.label, mn, gbs_mn, 100.0 * gbs_mn / PEAK_BW_GBS, md, gbs_md,
            });
        }
    }

    // 3. P7-L1C / P7-L3: Cold MoE NVFP4 B=1 (4 GiB rotating experts across both slabs!)
    {
        std.debug.print("\n[3] P7-L1C/L3: Cold MoE NVFP4 B=1 k=8 (4 GiB across 2x256 experts, split vs fused)\n", .{});
        const p_gu_base = try ctx.pipeline("moe_gate_up_swiglu_nvfp4_v2");
        defer p_gu_base.deinit();
        const p_gu_2r = try ctx.pipeline("p7_moe_gu_tg64_2r_split");
        defer p_gu_2r.deinit();
        const p_gu_fused = try ctx.pipeline("p7_moe_gu_tg64_2r_fused");
        defer p_gu_fused.deinit();
        const p_dn_base = try ctx.pipeline("moe_down_nvfp4_v2");
        defer p_dn_base.deinit();
        const p_dn_4r = try ctx.pipeline("p7_moe_dn_tg64_4r");
        defer p_dn_4r.deinit();

        const inds = inds_buf.slice(u32);
        const gu_bytes: usize = 8 * (2 * 2048 * 2048 + 2 * 2048 * 256);
        var t_gu: [3][N_REPS]f64 = undefined;
        var rot: usize = 0;
        for (0..(N_WARM + N_REPS)) |it| {
            for (0..3) |vi| {
                const slab_idx = (rot / 32) % 2;
                const base_e = (rot * 8) % 256;
                rot += 1;
                for (0..8) |k| inds[k] = @intCast((base_e + k) % 256);
                const mp = BenchMoeP{ .M = 1, .N = 2048, .K = 4096, .top_k = 8 };
                try ctx.cmdBegin();
                const pa = ctx.pushConstants(BenchMoeP, &mp);
                try ctx.encBegin();
                if (vi == 0) {
                    ctx.setPipeline(p_gu_base);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, inds_buf.gpuAddr());
                    at.setAddr(2, slabs[slab_idx]);
                    at.setAddr(3, s_slab.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, slabs[slab_idx] + 1024 * 1024 * 1024);
                    at.setAddr(6, s_slab.gpuAddr() + 256 * 1024 * 1024);
                    at.setAddr(7, s2_buf.gpuAddr());
                    at.setAddr(8, y_buf.gpuAddr());
                    at.setAddr(9, pa);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(2048 / 4, 8, 1, 128, 1, 1);
                } else if (vi == 1) {
                    ctx.setPipeline(p_gu_2r);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, inds_buf.gpuAddr());
                    at.setAddr(2, slabs[slab_idx]);
                    at.setAddr(3, s_slab.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, slabs[slab_idx] + 1024 * 1024 * 1024);
                    at.setAddr(6, s_slab.gpuAddr() + 256 * 1024 * 1024);
                    at.setAddr(7, s2_buf.gpuAddr());
                    at.setAddr(8, y_buf.gpuAddr());
                    at.setAddr(9, pa);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(2048 / 4, 8, 1, 64, 1, 1);
                } else {
                    ctx.setPipeline(p_gu_fused);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, inds_buf.gpuAddr());
                    at.setAddr(2, slabs[slab_idx]);
                    at.setAddr(3, s_slab.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, y_buf.gpuAddr());
                    at.setAddr(6, pa);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(2048 / 4, 8, 1, 64, 1, 1);
                }
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= N_WARM) {
                    const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    t_gu[vi][it - N_WARM] = @as(f64, @floatFromInt(dt)) / 1e6;
                }
            }
        }
        const gu_lbls = [_][]const u8{ "moe_gu_nvfp4_v2 (P6 tg128 1R)", "p7_moe_gu tg64 2R split shift", "p7_moe_gu tg64 2R FUSED uchar2" };
        for (gu_lbls, 0..) |lbl, vi| {
            const mn = minF64(&t_gu[vi]);
            const md = medianF64(&t_gu[vi]);
            const gbs = (@as(f64, @floatFromInt(gu_bytes)) / 1e9) / (mn / 1e3);
            std.debug.print("    {s:<32}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms | x60L={d:5.2} ms\n", .{
                lbl, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, md, md * 60.0,
            });
        }

        const dn_bytes: usize = 8 * (4096 * 1024 + 4096 * 128);
        var t_dn: [2][N_REPS]f64 = undefined;
        for (0..(N_WARM + N_REPS)) |it| {
            for (0..2) |vi| {
                const slab_idx = (rot / 32) % 2;
                const base_e = (rot * 8) % 256;
                rot += 1;
                for (0..8) |k| inds[k] = @intCast((base_e + k) % 256);
                const mp = BenchMoeP{ .M = 1, .N = 4096, .K = 2048, .top_k = 8 };
                try ctx.cmdBegin();
                const pa = ctx.pushConstants(BenchMoeP, &mp);
                try ctx.encBegin();
                ctx.setPipeline(if (vi == 0) p_dn_base else p_dn_4r);
                at.setAddr(0, x_buf.gpuAddr());
                at.setAddr(1, inds_buf.gpuAddr());
                at.setAddr(2, slabs[slab_idx]);
                at.setAddr(3, s_slab.gpuAddr());
                at.setAddr(4, s2_buf.gpuAddr());
                at.setAddr(5, y_buf.gpuAddr());
                at.setAddr(6, pa);
                ctx.setArgTable(at);
                ctx.dispatchTg(if (vi == 0) 4096 / 4 else 4096 / 8, 8, 1, if (vi == 0) 128 else 64, 1, 1);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= N_WARM) {
                    const dt = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                    t_dn[vi][it - N_WARM] = @as(f64, @floatFromInt(dt)) / 1e6;
                }
            }
        }
        const dn_lbls = [_][]const u8{ "moe_down_nvfp4_v2 (P6 tg128 1R)", "p7_moe_dn tg64 4R shift" };
        for (dn_lbls, 0..) |lbl, vi| {
            const mn = minF64(&t_dn[vi]);
            const md = medianF64(&t_dn[vi]);
            const gbs = (@as(f64, @floatFromInt(dn_bytes)) / 1e9) / (mn / 1e3);
            std.debug.print("    {s:<32}: min={d:6.3} ms ({d:6.1} GB/s, {d:5.1}%) | med={d:6.3} ms | x60L={d:5.2} ms\n", .{
                lbl, mn, gbs, 100.0 * gbs / PEAK_BW_GBS, md, md * 60.0,
            });
        }
    }

    // 4. P7-L2: MoE Verify B=8 & B=12 (1R x 4T baseline vs tg=64 2R x 4T / 4R x 2T)
    {
        std.debug.print("\n[4] P7-L2: MoE Verify B=8 & B=12 (1R baseline vs tg=64 multi-row)\n", .{});
        const p_bkt = try ctx.pipeline("moe_build_expert_buckets");
        defer p_bkt.deinit();
        const p_vgu_base = try ctx.pipeline("moe_verify_gate_up_swiglu_nvfp4");
        defer p_vgu_base.deinit();
        const p_vgu_2r = try ctx.pipeline("p7_moe_verify_gu_2r4t");
        defer p_vgu_2r.deinit();
        const p_vdn_base = try ctx.pipeline("moe_verify_down_nvfp4");
        defer p_vdn_base.deinit();
        const p_vdn_4r = try ctx.pipeline("p7_moe_verify_dn_4r2t");
        defer p_vdn_4r.deinit();

        const inds = inds_buf.slice(u32);
        for ([_]u32{ 8, 12 }) |B_ver| {
            // Realistic correlated routing: ~40 unique experts for B=8, ~52 for B=12
            const n_uniq: u32 = if (B_ver == 8) 40 else 52;
            for (0..B_ver) |t| {
                for (0..8) |k| inds[t * 8 + k] = @intCast(((t * 5 + k * 7) % n_uniq) * 4);
            }
            const bp = kernels.MoeBucketParams{ .total_routes = B_ver * 8, .num_experts = 256 };
            try ctx.cmdBegin();
            const bpa = ctx.pushConstants(kernels.MoeBucketParams, &bp);
            at.setAddr(0, inds_buf.gpuAddr());
            at.setAddr(1, offs_buf.gpuAddr());
            at.setAddr(2, srts_buf.gpuAddr());
            at.setAddr(3, bpa);
            try ctx.encBegin();
            ctx.setPipeline(p_bkt);
            ctx.setArgTable(at);
            ctx.dispatchTg(1, 1, 1, 256, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var t_vgu: [2][8]f64 = undefined;
            var t_vdn: [2][8]f64 = undefined;
            const mp_gu = kernels.MoePrefillParams{ .B = B_ver, .N = 2048, .K = 4096 };
            const mp_dn = kernels.MoePrefillParams{ .B = B_ver, .N = 4096, .K = 2048 };
            for (0..10) |it| {
                const sb_idx = it % 2;
                for (0..2) |vi| {
                    try ctx.cmdBegin();
                    const pa = ctx.pushConstants(kernels.MoePrefillParams, &mp_gu);
                    try ctx.encBegin();
                    ctx.setPipeline(if (vi == 0) p_vgu_base else p_vgu_2r);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, offs_buf.gpuAddr());
                    at.setAddr(2, srts_buf.gpuAddr());
                    at.setAddr(3, slabs[sb_idx]);
                    at.setAddr(4, s_slab.gpuAddr());
                    at.setAddr(5, s2_buf.gpuAddr());
                    at.setAddr(6, slabs[sb_idx] + 1024 * 1024 * 1024);
                    at.setAddr(7, s_slab.gpuAddr() + 256 * 1024 * 1024);
                    at.setAddr(8, s2_buf.gpuAddr());
                    at.setAddr(9, y_buf.gpuAddr());
                    at.setAddr(10, pa);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(2048 / 4, 256, 1, if (vi == 0) 128 else 64, 1, 1);
                    ctx.encEnd();
                    const t1 = try ctx.submitAndWait();

                    try ctx.cmdBegin();
                    const pa2 = ctx.pushConstants(kernels.MoePrefillParams, &mp_dn);
                    try ctx.encBegin();
                    ctx.setPipeline(if (vi == 0) p_vdn_base else p_vdn_4r);
                    at.setAddr(0, y_buf.gpuAddr());
                    at.setAddr(1, offs_buf.gpuAddr());
                    at.setAddr(2, srts_buf.gpuAddr());
                    at.setAddr(3, slabs[sb_idx]);
                    at.setAddr(4, s_slab.gpuAddr());
                    at.setAddr(5, s2_buf.gpuAddr());
                    at.setAddr(6, x_buf.gpuAddr());
                    at.setAddr(7, pa2);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(if (vi == 0) 4096 / 4 else 4096 / 8, 256, 1, if (vi == 0) 128 else 64, 1, 1);
                    ctx.encEnd();
                    const t2 = try ctx.submitAndWait();
                    if (it >= 2) {
                        t_vgu[vi][it - 2] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                        t_vdn[vi][it - 2] = @as(f64, @floatFromInt(if (t2.gpu_end_ns > t2.gpu_start_ns) t2.gpu_end_ns - t2.gpu_start_ns else t2.wall_ns)) / 1e6;
                    }
                }
            }
            std.debug.print("  B={d} ({d} unique experts):\n", .{ B_ver, n_uniq });
            std.debug.print("    verify_gu base (tg128 1R x 4T)  : min={d:6.3} ms | med={d:6.3} ms | x60L={d:5.1} ms\n", .{ minF64(&t_vgu[0]), medianF64(&t_vgu[0]), medianF64(&t_vgu[0]) * 60.0 });
            std.debug.print("    verify_gu p7   (tg64  2R x 4T)  : min={d:6.3} ms | med={d:6.3} ms | x60L={d:5.1} ms\n", .{ minF64(&t_vgu[1]), medianF64(&t_vgu[1]), medianF64(&t_vgu[1]) * 60.0 });
            std.debug.print("    verify_dn base (tg128 1R x 8T)  : min={d:6.3} ms | med={d:6.3} ms | x60L={d:5.1} ms\n", .{ minF64(&t_vdn[0]), medianF64(&t_vdn[0]), medianF64(&t_vdn[0]) * 60.0 });
            std.debug.print("    verify_dn p7   (tg64  4R x 2T)  : min={d:6.3} ms | med={d:6.3} ms | x60L={d:5.1} ms\n", .{ minF64(&t_vdn[1]), medianF64(&t_vdn[1]), medianF64(&t_vdn[1]) * 60.0 });
        }
    }

    // 5. P7-L5: MoE Prefill B=1024 vs B=2048 (4-SG BM=32 vs 8-SG BM=64)
    {
        std.debug.print("\n[5] P7-L5: MoE Prefill B=1024 & B=2048 (4-SG BM=32 vs 8-SG BM=64)\n", .{});
        const p_bkt = try ctx.pipeline("moe_build_expert_buckets");
        defer p_bkt.deinit();
        const p_gu_v2 = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_v2");
        defer p_gu_v2.deinit();
        const p_gu_64 = try ctx.pipeline("p7_moe_prefill_gu_bm64_sg8");
        defer p_gu_64.deinit();
        const p_dn_v1 = try ctx.pipeline("moe_prefill_down_nvfp4");
        defer p_dn_v1.deinit();
        const p_dn_64 = try ctx.pipeline("p7_moe_prefill_dn_bm64_sg8");
        defer p_dn_64.deinit();

        const inds = inds_buf.slice(u32);
        for ([_]u32{ 1024, 2048 }) |B_pf| {
            for (0..B_pf) |t| {
                for (0..8) |k| inds[t * 8 + k] = @intCast((t * 7 + k * 29) % 256);
            }
            const bp = kernels.MoeBucketParams{ .total_routes = B_pf * 8, .num_experts = 256 };
            try ctx.cmdBegin();
            const bpa = ctx.pushConstants(kernels.MoeBucketParams, &bp);
            at.setAddr(0, inds_buf.gpuAddr());
            at.setAddr(1, offs_buf.gpuAddr());
            at.setAddr(2, srts_buf.gpuAddr());
            at.setAddr(3, bpa);
            try ctx.encBegin();
            ctx.setPipeline(p_bkt);
            ctx.setArgTable(at);
            ctx.dispatchTg(1, 1, 1, 256, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var t_gu: [2][6]f64 = undefined;
            var t_dn: [2][6]f64 = undefined;
            const mp_gu = kernels.MoePrefillParams{ .B = B_pf, .N = 2048, .K = 4096 };
            const mp_dn = kernels.MoePrefillParams{ .B = B_pf, .N = 4096, .K = 2048 };
            for (0..8) |it| {
                for (0..2) |vi| {
                    const pp_gu = if (vi == 0) p_gu_v2 else p_gu_64;
                    const nsg_gu: u32 = if (vi == 0) 4 else 8;
                    try ctx.cmdBegin();
                    const pa = ctx.pushConstants(kernels.MoePrefillParams, &mp_gu);
                    try ctx.encBegin();
                    ctx.setPipeline(pp_gu);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, offs_buf.gpuAddr());
                    at.setAddr(2, srts_buf.gpuAddr());
                    at.setAddr(3, slabs[0]);
                    at.setAddr(4, s_slab.gpuAddr());
                    at.setAddr(5, s2_buf.gpuAddr());
                    at.setAddr(6, slabs[1]);
                    at.setAddr(7, s_slab.gpuAddr() + 256 * 1024 * 1024);
                    at.setAddr(8, s2_buf.gpuAddr());
                    at.setAddr(9, y_buf.gpuAddr());
                    at.setAddr(10, pa);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(2048 / 64, 256, 1, pp_gu.simdWidth() * nsg_gu, 1, 1);
                    ctx.encEnd();
                    const t1 = try ctx.submitAndWait();

                    const pp_dn = if (vi == 0) p_dn_v1 else p_dn_64;
                    const nsg_dn: u32 = if (vi == 0) 4 else 8;
                    try ctx.cmdBegin();
                    const pa2 = ctx.pushConstants(kernels.MoePrefillParams, &mp_dn);
                    try ctx.encBegin();
                    ctx.setPipeline(pp_dn);
                    at.setAddr(0, y_buf.gpuAddr());
                    at.setAddr(1, offs_buf.gpuAddr());
                    at.setAddr(2, srts_buf.gpuAddr());
                    at.setAddr(3, slabs[0]);
                    at.setAddr(4, s_slab.gpuAddr());
                    at.setAddr(5, s2_buf.gpuAddr());
                    at.setAddr(6, x_buf.gpuAddr());
                    at.setAddr(7, pa2);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(4096 / 64, 256, 1, pp_dn.simdWidth() * nsg_dn, 1, 1);
                    ctx.encEnd();
                    const t2 = try ctx.submitAndWait();
                    if (it >= 2) {
                        t_gu[vi][it - 2] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                        t_dn[vi][it - 2] = @as(f64, @floatFromInt(if (t2.gpu_end_ns > t2.gpu_start_ns) t2.gpu_end_ns - t2.gpu_start_ns else t2.wall_ns)) / 1e6;
                    }
                }
            }
            const gu_base_ms = medianF64(&t_gu[0]);
            const gu_p7_ms = medianF64(&t_gu[1]);
            const dn_base_ms = medianF64(&t_dn[0]);
            const dn_p7_ms = medianF64(&t_dn[1]);
            std.debug.print("  B={d} ({d} tok/expert avg):\n", .{ B_pf, (B_pf * 8) / 256 });
            std.debug.print("    prefill_gu 4-SG BM=32           : med={d:6.2} ms | x60L={d:6.1} ms ({d:6.1} tok/s)\n", .{ gu_base_ms, gu_base_ms * 60.0, @as(f64, @floatFromInt(B_pf)) / (gu_base_ms * 60.0 / 1e3) });
            std.debug.print("    prefill_gu 8-SG BM=64           : med={d:6.2} ms | x60L={d:6.1} ms ({d:6.1} tok/s)\n", .{ gu_p7_ms, gu_p7_ms * 60.0, @as(f64, @floatFromInt(B_pf)) / (gu_p7_ms * 60.0 / 1e3) });
            std.debug.print("    prefill_dn 4-SG BM=32           : med={d:6.2} ms | x60L={d:6.1} ms ({d:6.1} tok/s)\n", .{ dn_base_ms, dn_base_ms * 60.0, @as(f64, @floatFromInt(B_pf)) / (dn_base_ms * 60.0 / 1e3) });
            std.debug.print("    prefill_dn 8-SG BM=64           : med={d:6.2} ms | x60L={d:6.1} ms ({d:6.1} tok/s)\n", .{ dn_p7_ms, dn_p7_ms * 60.0, @as(f64, @floatFromInt(B_pf)) / (dn_p7_ms * 60.0 / 1e3) });
        }
    }

    // 6. P7-L8: Long-Context FlashDecode (L=32768 & L=131072, B=1, B=8, B=12)
    {
        std.debug.print("\n[6] P7-L8: Long-Context FlashDecode (BK=8 base vs BK=64 vec vs Shared-KV)\n", .{});
        const p_fd_base = try ctx.pipeline("flash_decode_splitk");
        defer p_fd_base.deinit();
        const p_fd_bk64 = try ctx.pipeline("p7_flash_decode_bk64_splitk");
        defer p_fd_bk64.deinit();
        const p_fd_shkv = try ctx.pipeline("p7_flash_decode_shared_kv_splitk");
        defer p_fd_shkv.deinit();

        const max_l: u32 = 131072 + 16;
        const kv_k = try ctx.allocBuf(8 * @as(usize, max_l) * 64 * 2); // 134 MiB
        defer ctx.freeBuf(kv_k);
        const kv_v = try ctx.allocBuf(8 * @as(usize, max_l) * 64 * 2);
        defer ctx.freeBuf(kv_v);
        const part_o = try ctx.allocBuf(12 * 32 * 64 * 64 * 4);
        defer ctx.freeBuf(part_o);
        const part_ml = try ctx.allocBuf(12 * 32 * 64 * 8);
        defer ctx.freeBuf(part_ml);
        try ctx.commitResidency();
        @memset(kv_k.contents()[0..kv_k.size()], 0x3C);
        @memset(kv_v.contents()[0..kv_v.size()], 0x3C);

        const cases = [_]struct { pos: u32, B: u32, splits: u32 }{
            .{ .pos = 32768, .B = 1, .splits = 16 },
            .{ .pos = 32768, .B = 8, .splits = 16 },
            .{ .pos = 131072, .B = 1, .splits = 32 },
            .{ .pos = 131072, .B = 8, .splits = 32 },
            .{ .pos = 131072, .B = 12, .splits = 32 },
        };
        for (cases) |c| {
            const fp = kernels.FlashDecodeParams{
                .B = c.B,
                .HQ = 64,
                .HK = 8,
                .pos_offset = c.pos,
                .kv_capacity = max_l,
                .is_sliding = 0,
                .kv_mode = 0,
                .num_splits = c.splits,
                .gate_row_stride = 9216,
                .gate_col_offset = 5120,
            };
            var tf: [3][8]f64 = undefined;
            for (0..10) |it| {
                for (0..3) |vi| {
                    try ctx.cmdBegin();
                    const pa = ctx.pushConstants(kernels.FlashDecodeParams, &fp);
                    try ctx.encBegin();
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, kv_k.gpuAddr());
                    at.setAddr(2, kv_v.gpuAddr());
                    at.setAddr(3, s2_buf.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, part_o.gpuAddr());
                    at.setAddr(6, part_ml.gpuAddr());
                    at.setAddr(7, pa);
                    ctx.setArgTable(at);
                    if (vi == 0) {
                        ctx.setPipeline(p_fd_base);
                        ctx.dispatchTg(c.splits, 8, c.B, 256, 1, 1);
                    } else if (vi == 1) {
                        ctx.setPipeline(p_fd_bk64);
                        ctx.dispatchTg(c.splits, 8, c.B, 256, 1, 1);
                    } else {
                        ctx.setPipeline(p_fd_shkv);
                        ctx.dispatchTg(c.splits, 8, 1, 256, 1, 1);
                    }
                    ctx.encEnd();
                    const t = try ctx.submitAndWait();
                    if (it >= 2) {
                        tf[vi][it - 2] = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e6;
                    }
                }
            }
            std.debug.print("  L={d} B={d} splits={d}: base(BK=8)={d:.3}ms | BK=64={d:.3}ms ({d:.2}x) | SharedKV-BK64={d:.3}ms ({d:.2}x) [x16L={d:.1}ms]\n", .{
                c.pos,
                c.B,
                c.splits,
                medianF64(&tf[0]),
                medianF64(&tf[1]),
                medianF64(&tf[0]) / @max(medianF64(&tf[1]), 1e-6),
                medianF64(&tf[2]),
                medianF64(&tf[0]) / @max(medianF64(&tf[2]), 1e-6),
                medianF64(&tf[2]) * 16.0,
            });
        }
    }

    // 7. Round-2 Follow-up: FP4_LUT + Fused [gate;up] + uchar2 on B=1 MoE & B=8/12 MoE Verify
    {
        std.debug.print("\n[7] Round-2 Follow-up: FP4_LUT + Fused [gate;up] + uchar2 (B=1 & B=8/12 Verify)\n", .{});
        const p_gu_v2 = try ctx.pipeline("moe_gate_up_swiglu_nvfp4_v2");
        defer p_gu_v2.deinit();
        const p_gu_f1r = try ctx.pipeline("p7_r2_moe_gu_tg128_1r_fused_lut");
        defer p_gu_f1r.deinit();
        const inds = inds_buf.slice(u32);
        const gu_bytes: usize = 8 * (2 * 2048 * 2048 + 2 * 2048 * 256);
        var t_b1: [2][N_REPS]f64 = undefined;
        var rot: usize = 0;
        for (0..(N_WARM + N_REPS)) |it| {
            for (0..2) |vi| {
                const sb = (rot / 32) % 2;
                const be = (rot * 8) % 256;
                rot += 1;
                for (0..8) |k| inds[k] = @intCast((be + k) % 256);
                const mp = BenchMoeP{ .M = 1, .N = 2048, .K = 4096, .top_k = 8 };
                try ctx.cmdBegin();
                const pa = ctx.pushConstants(BenchMoeP, &mp);
                try ctx.encBegin();
                if (vi == 0) {
                    ctx.setPipeline(p_gu_v2);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, inds_buf.gpuAddr());
                    at.setAddr(2, slabs[sb]);
                    at.setAddr(3, s_slab.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, slabs[sb] + 1024 * 1024 * 1024);
                    at.setAddr(6, s_slab.gpuAddr() + 256 * 1024 * 1024);
                    at.setAddr(7, s2_buf.gpuAddr());
                    at.setAddr(8, y_buf.gpuAddr());
                    at.setAddr(9, pa);
                } else {
                    ctx.setPipeline(p_gu_f1r);
                    at.setAddr(0, x_buf.gpuAddr());
                    at.setAddr(1, inds_buf.gpuAddr());
                    at.setAddr(2, slabs[sb]);
                    at.setAddr(3, s_slab.gpuAddr());
                    at.setAddr(4, s2_buf.gpuAddr());
                    at.setAddr(5, y_buf.gpuAddr());
                    at.setAddr(6, pa);
                }
                ctx.setArgTable(at);
                ctx.dispatchTg(2048 / 4, 8, 1, 128, 1, 1);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= N_WARM) {
                    t_b1[vi][it - N_WARM] = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e6;
                }
            }
        }
        std.debug.print("  B=1 MoE GU split (P6 v2)          : min={d:6.3} ms ({d:6.1} GB/s) | med={d:6.3} ms | x60L={d:5.2} ms\n", .{ minF64(&t_b1[0]), (@as(f64, @floatFromInt(gu_bytes)) / 1e9) / (minF64(&t_b1[0]) / 1e3), medianF64(&t_b1[0]), medianF64(&t_b1[0]) * 60.0 });
        std.debug.print("  B=1 MoE GU FUSED 1R LUT           : min={d:6.3} ms ({d:6.1} GB/s) | med={d:6.3} ms | x60L={d:5.2} ms\n", .{ minF64(&t_b1[1]), (@as(f64, @floatFromInt(gu_bytes)) / 1e9) / (minF64(&t_b1[1]) / 1e3), medianF64(&t_b1[1]), medianF64(&t_b1[1]) * 60.0 });

        const p_bkt = try ctx.pipeline("moe_build_expert_buckets");
        defer p_bkt.deinit();
        const p_vgu_base = try ctx.pipeline("moe_verify_gate_up_swiglu_nvfp4");
        defer p_vgu_base.deinit();
        const p_vgu_2r4t = try ctx.pipeline("p7_r2_moe_verify_gu_2r4t_lut_fused");
        defer p_vgu_2r4t.deinit();
        const p_vgu_2r2t = try ctx.pipeline("p7_r2_moe_verify_gu_2r2t_lut_fused_u4");
        defer p_vgu_2r2t.deinit();
        const p_vdn_base = try ctx.pipeline("moe_verify_down_nvfp4");
        defer p_vdn_base.deinit();
        const p_vdn_4r2t = try ctx.pipeline("p7_r2_moe_verify_dn_4r2t_lut");
        defer p_vdn_4r2t.deinit();
        const p_vdn_4r4t = try ctx.pipeline("p7_r2_moe_verify_dn_4r4t_lut_u4");
        defer p_vdn_4r4t.deinit();

        for ([_]u32{ 8, 12 }) |B_ver| {
            const n_uniq: u32 = if (B_ver == 8) 40 else 52;
            for (0..B_ver) |t| {
                for (0..8) |k| inds[t * 8 + k] = @intCast(((t * 5 + k * 7) % n_uniq) * 4);
            }
            const bp = kernels.MoeBucketParams{ .total_routes = B_ver * 8, .num_experts = 256 };
            try ctx.cmdBegin();
            const bpa = ctx.pushConstants(kernels.MoeBucketParams, &bp);
            at.setAddr(0, inds_buf.gpuAddr());
            at.setAddr(1, offs_buf.gpuAddr());
            at.setAddr(2, srts_buf.gpuAddr());
            at.setAddr(3, bpa);
            try ctx.encBegin();
            ctx.setPipeline(p_bkt);
            ctx.setArgTable(at);
            ctx.dispatchTg(1, 1, 1, 256, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var t_gu: [3][8]f64 = undefined;
            var t_dn: [3][8]f64 = undefined;
            const mp_gu = kernels.MoePrefillParams{ .B = B_ver, .N = 2048, .K = 4096 };
            const mp_dn = kernels.MoePrefillParams{ .B = B_ver, .N = 4096, .K = 2048 };
            for (0..10) |it| {
                const sb = it % 2;
                for (0..3) |vi| {
                    try ctx.cmdBegin();
                    const pa = ctx.pushConstants(kernels.MoePrefillParams, &mp_gu);
                    try ctx.encBegin();
                    if (vi == 0) {
                        ctx.setPipeline(p_vgu_base);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, offs_buf.gpuAddr());
                        at.setAddr(2, srts_buf.gpuAddr());
                        at.setAddr(3, slabs[sb]);
                        at.setAddr(4, s_slab.gpuAddr());
                        at.setAddr(5, s2_buf.gpuAddr());
                        at.setAddr(6, slabs[sb] + 1024 * 1024 * 1024);
                        at.setAddr(7, s_slab.gpuAddr() + 256 * 1024 * 1024);
                        at.setAddr(8, s2_buf.gpuAddr());
                        at.setAddr(9, y_buf.gpuAddr());
                        at.setAddr(10, pa);
                        ctx.setArgTable(at);
                        ctx.dispatchTg(2048 / 4, 256, 1, 128, 1, 1);
                    } else {
                        ctx.setPipeline(if (vi == 1) p_vgu_2r4t else p_vgu_2r2t);
                        at.setAddr(0, x_buf.gpuAddr());
                        at.setAddr(1, offs_buf.gpuAddr());
                        at.setAddr(2, srts_buf.gpuAddr());
                        at.setAddr(3, slabs[sb]);
                        at.setAddr(4, s_slab.gpuAddr());
                        at.setAddr(5, s2_buf.gpuAddr());
                        at.setAddr(6, y_buf.gpuAddr());
                        at.setAddr(7, pa);
                        ctx.setArgTable(at);
                        ctx.dispatchTg(2048 / 4, 256, 1, 64, 1, 1);
                    }
                    ctx.encEnd();
                    const t1 = try ctx.submitAndWait();

                    try ctx.cmdBegin();
                    const pa2 = ctx.pushConstants(kernels.MoePrefillParams, &mp_dn);
                    try ctx.encBegin();
                    ctx.setPipeline(if (vi == 0) p_vdn_base else if (vi == 1) p_vdn_4r2t else p_vdn_4r4t);
                    at.setAddr(0, y_buf.gpuAddr());
                    at.setAddr(1, offs_buf.gpuAddr());
                    at.setAddr(2, srts_buf.gpuAddr());
                    at.setAddr(3, slabs[sb]);
                    at.setAddr(4, s_slab.gpuAddr());
                    at.setAddr(5, s2_buf.gpuAddr());
                    at.setAddr(6, x_buf.gpuAddr());
                    at.setAddr(7, pa2);
                    ctx.setArgTable(at);
                    ctx.dispatchTg(if (vi == 0) 4096 / 4 else 4096 / 8, 256, 1, if (vi == 0) 128 else 64, 1, 1);
                    ctx.encEnd();
                    const t2 = try ctx.submitAndWait();
                    if (it >= 2) {
                        t_gu[vi][it - 2] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                        t_dn[vi][it - 2] = @as(f64, @floatFromInt(if (t2.gpu_end_ns > t2.gpu_start_ns) t2.gpu_end_ns - t2.gpu_start_ns else t2.wall_ns)) / 1e6;
                    }
                }
            }
            std.debug.print("  Verify B={d}:\n", .{B_ver});
            std.debug.print("    GU base (tg128 1Rx4T split)     : med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_gu[0]), medianF64(&t_gu[0]) * 60.0 });
            std.debug.print("    GU R2   (tg64  2Rx4T LUT fused) : med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_gu[1]), medianF64(&t_gu[1]) * 60.0 });
            std.debug.print("    GU R2   (tg64  2Rx2T LUT u4 fus): med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_gu[2]), medianF64(&t_gu[2]) * 60.0 });
            std.debug.print("    DN base (tg128 1Rx8T)           : med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_dn[0]), medianF64(&t_dn[0]) * 60.0 });
            std.debug.print("    DN R2   (tg64  4Rx2T LUT u2)    : med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_dn[1]), medianF64(&t_dn[1]) * 60.0 });
            std.debug.print("    DN R2   (tg64  4Rx4T LUT u4)    : med={d:6.3} ms | x60L={d:5.1} ms\n", .{ medianF64(&t_dn[2]), medianF64(&t_dn[2]) * 60.0 });
        }
    }
}

fn runPhase8Microbenches(ctx: *metal.Context) !void {
    const PEAK_BW_GBS: f64 = 990.0;
    const at = try ctx.argTable(12);
    defer at.deinit();
    var ks = try kernels.KernelSet.init(ctx);
    defer ks.deinit();

    std.debug.print("\n=== Phase 8A Silicon Microbenchmarks (M5 Ultra) ===\n", .{});

    // 1. P8-L2: Sharded LM Head (V_local=101024, K=8192) — Scalar GEMV vs NAX BF16 (16x64/32x64) vs NAX FP8
    {
        std.debug.print("\n[1] P8-L2: Sharded lm_head [M, 8192] x [101024, 8192] (BF16=1.65 GiB, FP8=0.83 GiB)\n", .{});
        const V: u32 = 101024;
        const K: u32 = 8192;
        const x_bf = try ctx.allocBuf(32 * K * 2);
        defer ctx.freeBuf(x_bf);
        const x_h = try ctx.allocBuf(32 * K * 2);
        defer ctx.freeBuf(x_h);
        const w_bf = try ctx.allocBuf(@as(usize, V) * K * 2);
        defer ctx.freeBuf(w_bf);
        const w_fp8 = try ctx.allocBuf(@as(usize, V) * K);
        defer ctx.freeBuf(w_fp8);
        const w_sc = try ctx.allocBuf(@as(usize, V) * 4);
        defer ctx.freeBuf(w_sc);
        const out = try ctx.allocBuf(32 * @as(usize, V) * 4);
        defer ctx.freeBuf(out);
        try ctx.commitResidency();
        @memset(x_bf.contents()[0..x_bf.size()], 0x3C);
        @memset(x_h.contents()[0..x_h.size()], 0x3C);
        @memset(w_bf.contents()[0..w_bf.size()], 0x3C);
        @memset(w_fp8.contents()[0..w_fp8.size()], 0x38);
        for (w_sc.slice(f32)) |*s| s.* = 0.05;

        const p_lm_bf16 = try ctx.pipeline("lm_head_sharded_bf16");
        defer p_lm_bf16.deinit();
        const p_lm_nax16 = try ctx.pipeline("lm_head_sharded_bf16_nax");
        defer p_lm_nax16.deinit();
        const p_lm_nax32 = try ctx.pipeline("lm_head_sharded_bf16_nax32");
        defer p_lm_nax32.deinit();
        const p_lm_fp8_16 = try ctx.pipeline("lm_head_sharded_fp8_nax");
        defer p_lm_fp8_16.deinit();
        const p_lm_fp8_32 = try ctx.pipeline("lm_head_sharded_fp8_nax32");
        defer p_lm_fp8_32.deinit();

        const sw = p_lm_nax16.simdWidth();
        for ([_]u32{ 7, 8, 12, 16, 28, 32 }) |M| {
            const lp = kernels.LmHeadParams{ .M = M, .V_local = V, .K = K, .group_size = 0, .output_multiplier = constants.OUTPUT_MULTIPLIER, .softcap = constants.FINAL_LOGIT_SOFTCAP };
            var tt: [3][6]f64 = undefined;
            for (0..8) |it| {
                // 0: scalar BF16 GEMV
                try ctx.cmdBegin();
                const pa0 = ctx.pushConstants(kernels.LmHeadParams, &lp);
                try ctx.encBegin();
                ctx.setPipeline(p_lm_bf16);
                at.setAddr(0, x_bf.gpuAddr());
                at.setAddr(1, w_bf.gpuAddr());
                at.setAddr(2, out.gpuAddr());
                at.setAddr(3, pa0);
                ctx.setArgTable(at);
                ctx.dispatchTg((V + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
                ctx.encEnd();
                const t0 = try ctx.submitAndWait();

                // 1: NAX BF16 (16x64 for M<=16, 32x64 for M>16)
                try ctx.cmdBegin();
                const pa1 = ctx.pushConstants(kernels.LmHeadParams, &lp);
                try ctx.encBegin();
                const use32 = M > 16;
                ctx.setPipeline(if (use32) p_lm_nax32 else p_lm_nax16);
                at.setAddr(0, x_bf.gpuAddr());
                at.setAddr(1, w_bf.gpuAddr());
                at.setAddr(2, out.gpuAddr());
                at.setAddr(3, pa1);
                ctx.setArgTable(at);
                ctx.dispatchTg((V + 63) / 64, if (use32) (M + 31) / 32 else (M + 15) / 16, 1, sw * 4, 1, 1);
                ctx.encEnd();
                const t1 = try ctx.submitAndWait();

                // 2: NAX FP8 (with bf16->fp16 cast included!)
                try ctx.cmdBegin();
                const pa2 = ctx.pushConstants(kernels.LmHeadParams, &lp);
                try ctx.encBegin();
                ks.dispatchBf16ToFp16(ctx, x_bf.gpuAddr(), x_h.gpuAddr(), M * K);
                ctx.barrier();
                ctx.setPipeline(if (use32) p_lm_fp8_32 else p_lm_fp8_16);
                at.setAddr(0, x_h.gpuAddr());
                at.setAddr(1, w_fp8.gpuAddr());
                at.setAddr(2, w_sc.gpuAddr());
                at.setAddr(3, out.gpuAddr());
                at.setAddr(4, pa2);
                ctx.setArgTable(at);
                ctx.dispatchTg((V + 63) / 64, if (use32) (M + 31) / 32 else (M + 15) / 16, 1, sw * 4, 1, 1);
                ctx.encEnd();
                const t2 = try ctx.submitAndWait();

                if (it >= 2) {
                    tt[0][it - 2] = @as(f64, @floatFromInt(if (t0.gpu_end_ns > t0.gpu_start_ns) t0.gpu_end_ns - t0.gpu_start_ns else t0.wall_ns)) / 1e6;
                    tt[1][it - 2] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                    tt[2][it - 2] = @as(f64, @floatFromInt(if (t2.gpu_end_ns > t2.gpu_start_ns) t2.gpu_end_ns - t2.gpu_start_ns else t2.wall_ns)) / 1e6;
                }
            }
            const m0 = medianF64(&tt[0]);
            const m1 = medianF64(&tt[1]);
            const m2 = medianF64(&tt[2]);
            std.debug.print("  M={d:2}: scalar_bf16={d:6.3}ms | nax_bf16={d:6.3}ms ({d:.2}x, {d:5.1} GB/s) | nax_fp8={d:6.3}ms ({d:.2}x)\n", .{
                M, m0, m1, m0 / @max(m1, 1e-6), (1.655 / (m1 / 1e3)), m2, m0 / @max(m2, 1e-6),
            });
        }
    }

    // 2. P8-L5: Small-Batch MoE Crossover (B=16..256) — moe_verify_v3 (fused) vs moe_prefill (BM=32 fused)
    {
        std.debug.print("\n[2] P8-L5: Small-Batch MoE Crossover (moe_verify_v3 fused vs moe_prefill BM=32 fused)\n", .{});
        const E: usize = 256;
        const gu_exp_bytes: usize = 2 * 2048 * 2048; // 8 MiB/expert fused [gate;up]
        const gu_sc_bytes: usize = 2048 * 256 * 2; // 1 MiB/expert uchar2
        const dn_exp_bytes: usize = 4096 * 1024; // 4 MiB/expert
        const dn_sc_bytes: usize = 4096 * 128; // 0.5 MiB/expert

        const gu_w = try ctx.allocBuf(E * gu_exp_bytes);
        defer ctx.freeBuf(gu_w);
        const gu_sc = try ctx.allocBuf(E * gu_sc_bytes);
        defer ctx.freeBuf(gu_sc);
        const gu_s2 = try ctx.allocBuf(E * 8);
        defer ctx.freeBuf(gu_s2);
        const dn_w = try ctx.allocBuf(E * dn_exp_bytes);
        defer ctx.freeBuf(dn_w);
        const dn_sc = try ctx.allocBuf(E * dn_sc_bytes);
        defer ctx.freeBuf(dn_sc);
        const dn_s2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(dn_s2);
        const x_b = try ctx.allocBuf(256 * 4096 * 2);
        defer ctx.freeBuf(x_b);
        const mid_b = try ctx.allocBuf(256 * 8 * 2048 * 2);
        defer ctx.freeBuf(mid_b);
        const out_b = try ctx.allocBuf(256 * 8 * 4096 * 2);
        defer ctx.freeBuf(out_b);
        const inds_b = try ctx.allocBuf(256 * 8 * 4);
        defer ctx.freeBuf(inds_b);
        const offs_b = try ctx.allocBuf((E + 1 + E) * 4);
        defer ctx.freeBuf(offs_b);
        const srts_b = try ctx.allocBuf(256 * 8 * 4);
        defer ctx.freeBuf(srts_b);
        try ctx.commitResidency();

        @memset(gu_w.contents()[0..gu_w.size()], 0x33);
        @memset(gu_sc.contents()[0..gu_sc.size()], 0x38);
        @memset(dn_w.contents()[0..dn_w.size()], 0x33);
        @memset(dn_sc.contents()[0..dn_sc.size()], 0x38);
        for (gu_s2.slice(f32)) |*v| v.* = 0.05;
        for (dn_s2.slice(f32)) |*v| v.* = 0.05;
        @memset(x_b.contents()[0..x_b.size()], 0x3C);

        const inds = inds_b.slice(u32);
        for ([_]u32{ 16, 32, 56, 64, 96, 128, 192, 256 }) |B_m| {
            for (0..B_m) |t| {
                for (0..8) |k| inds[t * 8 + k] = @intCast((t * 17 + k * 31) % 256);
            }
            const gu_p = kernels.MoePrefillParams{ .B = B_m, .N = 2048, .K = 4096 };
            const dn_p = kernels.MoePrefillParams{ .B = B_m, .N = 4096, .K = 2048 };
            var tt: [2][6]f64 = undefined;
            for (0..8) |it| {
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeBuildBuckets(ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B_m * 8, 256);
                ctx.barrier();
                ks.dispatchMoeVerifyGateUpSwigluNvfp4Fused(ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_b.gpuAddr(), null, gu_p);
                ctx.barrier();
                ks.dispatchMoeVerifyDownNvfp4V3(ctx, mid_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_b.gpuAddr(), null, dn_p);
                ctx.encEnd();
                const t0 = try ctx.submitAndWait();

                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeBuildBuckets(ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B_m * 8, 256);
                ctx.barrier();
                ks.dispatchMoePrefillGateUpSwigluNvfp4Fused(ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_b.gpuAddr(), false, null, gu_p);
                ctx.barrier();
                ks.dispatchMoePrefillDownNvfp4(ctx, mid_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_b.gpuAddr(), dn_p);
                ctx.encEnd();
                const t1 = try ctx.submitAndWait();

                if (it >= 2) {
                    tt[0][it - 2] = @as(f64, @floatFromInt(if (t0.gpu_end_ns > t0.gpu_start_ns) t0.gpu_end_ns - t0.gpu_start_ns else t0.wall_ns)) / 1e6;
                    tt[1][it - 2] = @as(f64, @floatFromInt(if (t1.gpu_end_ns > t1.gpu_start_ns) t1.gpu_end_ns - t1.gpu_start_ns else t1.wall_ns)) / 1e6;
                }
            }
            const m0 = medianF64(&tt[0]);
            const m1 = medianF64(&tt[1]);
            std.debug.print("  B={d:3}: verify_v3={d:.3}ms (x60={d:5.1}ms) | prefill_bm32={d:.3}ms (x60={d:5.1}ms) | ratio={d:.2}x\n", .{
                B_m, m0, m0 * 60.0, m1, m1 * 60.0, m1 / @max(m0, 1e-6),
            });
        }
    }
    _ = PEAK_BW_GBS;
}

// ============================================================================
// Main Entrypoint & Unit Test Aggregation
// ============================================================================

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 2) {
        std.debug.print(
            \\muse-spark-metal ({s})
            \\Usage:
            \\  muse-spark-metal serve    [--mode exact|fp8|nvfp4] [--kv bf16|fp8|q4] [--ctx 65536] [--port 8085] [--rank 0|1]
            \\  muse-spark-metal bench    [--mode exact|fp8|nvfp4] [--kv bf16|fp8|q4] [--prompt-len 1024] [--decode-len 128] [--runs 6] [--rank 0|1]
            \\  muse-spark-metal logits   --corpus <file> --out <file.bin> [--num-eval 64] [--rank 0|1]
            \\  muse-spark-metal kld      --ref <ref.bin> [--mode exact|fp8|nvfp4] [--kv bf16|fp8|q4] [--rank 0|1]
            \\  muse-spark-metal longctx  --ctx <N> [--prompt-len <N>] [--depth 0.5] [--kv bf16|fp8|q4] [--alloc-only] [--rank 0|1]
            \\  muse-spark-metal hw-bench [--rank 0|1 --peer 192.168.0.1 --port 52666 --dev0 rdma_en13 --dev1 rdma_en4]
            \\
        , .{constants.MODEL_NAME});
        return 1;
    }

    const allocator = std.heap.c_allocator;
    const cmd = std.mem.span(argv[1]);
    const rest = argv[2..];

    const res: anyerror!void = blk: {
        if (std.mem.eql(u8, cmd, "serve")) {
            break :blk runServe(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "bench")) {
            break :blk runBench(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "logits")) {
            break :blk runLogits(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "kld")) {
            break :blk runKld(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "longctx")) {
            break :blk runLongCtx(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "hw-bench")) {
            break :blk runHwBench(allocator, rest);
        } else {
            std.debug.print("Unknown subcommand: {s}\n", .{cmd});
            return 1;
        }
    };

    res catch |err| {
        std.debug.print("[{s}] FAILED: {s}\n", .{ cmd, @errorName(err) });
        return 1;
    };
    return 0;
}

test "computeExactKldF64 identical and perturbed distributions" {
    const a = [_]f32{ 2.0, 5.0, -1.0, 0.5 };
    const r0 = computeExactKldF64(&a, &a);
    try std.testing.expect(r0.kl < 1e-12);
    try std.testing.expect(r0.top1);
    try std.testing.expect(r0.top5);

    const b = [_]f32{ 2.01, 4.99, -1.02, 0.51 };
    const r1 = computeExactKldF64(&a, &b);
    try std.testing.expect(r1.kl > 0.0 and r1.kl < 0.001);
    try std.testing.expect(r1.top1);
}

test {
    _ = constants;
    _ = tiger;
    _ = arena;
    _ = safetensors;
    _ = weights;
    _ = kernels;
    _ = tokenizer;
    _ = chat_template;
    _ = server;
    _ = multimodal;
    _ = speculative;
    _ = radix_cache;
    _ = @import("spec_tree.zig");
    _ = @import("radix_draft_cache.zig");
    _ = @import("media_cache.zig");
    _ = engine_mod;
}
