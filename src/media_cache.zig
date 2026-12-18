//! Rank-0 Bounded Host-Memory Multimodal Feature LRU Cache (Phase 7A Track 2).
//!
//! Architecture (TigerStyle Zig 0.17.1):
//! - Caches projected BF16 vision/audio encoder features (`num_tokens * HIDDEN_SIZE` u16 elements)
//!   and per-frame token counts (for multi-frame video timestamp interleaving) in bounded host RAM
//!   (default `DEFAULT_MAX_BYTES = 512 MiB`).
//! - Keyed by 32-byte deterministic domain-separated SHA-256 `MediaCacheKey` computed from
//!   `(kind: MediaKind, payload, format, detail)` using the exact length-prefixed hashing conventions
//!   of `radix_cache.AttachmentDigest`, preventing collisions across images, videos, audios, formats,
//!   or detail settings while remaining prompt-offset independent for cross-turn / cross-session reuse.
//! - O(1) lookup, MRU promotion, overwrite, and strict `max_bytes` LRU eviction via a hash map
//!   paired with an intrusive doubly-linked list of heap-allocated nodes (pointer-stable `get`).
//! - Atomic OOM safety and graceful skip of oversized single items (`item_bytes > max_bytes`).

const std = @import("std");
const constants = @import("constants.zig");
const radix_cache = @import("radix_cache.zig");
const tiger = @import("tiger.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Re-exported canonical multimodal attachment kind from `radix_cache.zig`.
pub const MediaKind = radix_cache.MediaKind;

/// 32-byte SHA-256 key uniquely identifying a normalized multimodal asset + encoding parameters.
pub const MediaCacheKey = [Sha256.digest_length]u8;

/// Default host memory cap for Rank-0 cached multimodal features (512 MiB).
pub const DEFAULT_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Projected multimodal embedding width (`8192` BF16 elements = 16 KiB per token).
pub const EMBED_DIM: usize = constants.HIDDEN_SIZE;

fn shaUpdateU64Le(hasher: *Sha256, val: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, val, .little);
    hasher.update(&buf);
}

fn shaUpdateLenPrefixed(hasher: *Sha256, bytes: []const u8) void {
    shaUpdateU64Le(hasher, @intCast(bytes.len));
    hasher.update(bytes);
}

/// Owned cached multimodal encoder features stored inside `MediaFeatureCache`.
pub const CachedMediaFeatures = struct {
    kind: MediaKind,
    num_tokens: u32,
    /// Pixel width (for images and video frames; 0 for audio).
    width: u32,
    /// Pixel height (for images and video frames; 0 for audio).
    height: u32,
    /// Number of decoded frames (`>= 1` for videos; `1` for images/audio).
    frame_count: u32,
    /// Per-frame token counts for multi-frame video timestamp interleaving (owned by cache).
    frame_tok_counts: []u32,
    /// Optional per-temporal-group timestamps in seconds for video cache hits (owned by cache).
    timestamps: []f64 = &.{},
    /// Optional tokens per temporal group for video cache hits.
    tokens_per_group: u32 = 0,
    /// Flattened BF16 projected embeddings (`num_tokens * EMBED_DIM` u16 elements, owned by cache).
    embeds_bf16: []u16,

    /// Returns the exact payload memory footprint of this entry in bytes.
    pub fn byteSize(self: *const CachedMediaFeatures) usize {
        return entryByteSize(self.embeds_bf16.len, self.frame_tok_counts.len);
    }
};

/// Input payload passed to `MediaFeatureCache.put` (cloned into cache-owned memory).
pub const EntryInput = struct {
    kind: MediaKind,
    num_tokens: u32,
    width: u32 = 0,
    height: u32 = 0,
    frame_count: u32 = 1,
    frame_tok_counts: []const u32 = &.{},
    timestamps: []const f64 = &.{},
    tokens_per_group: u32 = 0,
    embeds_bf16: []const u16,
};

/// Telemetry and memory-utilization snapshot for `MediaFeatureCache`.
pub const Stats = struct {
    entries: usize = 0,
    used_bytes: usize = 0,
    max_bytes: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    oversized_skips: u64 = 0,
};

/// Computes the exact byte footprint accounted against `max_bytes` for an entry.
pub inline fn entryByteSize(embeds_bf16_len: usize, frame_tok_counts_len: usize) usize {
    return embeds_bf16_len * @sizeOf(u16) + frame_tok_counts_len * @sizeOf(u32);
}

const MediaKeyContext = struct {
    pub fn hash(_: MediaKeyContext, key: MediaCacheKey) u64 {
        // Key is already a 32-byte cryptographic SHA-256 digest; first 64 bits are uniform.
        return std.mem.readInt(u64, key[0..8], .little);
    }

    pub fn eql(_: MediaKeyContext, a: MediaCacheKey, b: MediaCacheKey) bool {
        return std.mem.eql(u8, &a, &b);
    }
};

const Node = struct {
    key: MediaCacheKey,
    features: CachedMediaFeatures,
    byte_size: usize,
    prev: ?*Node = null,
    next: ?*Node = null,
};

const EntryMap = std.HashMapUnmanaged(MediaCacheKey, *Node, MediaKeyContext, 80);

/// Rank-0 bounded host-memory LRU cache for encoded multimodal BF16 features.
pub const MediaFeatureCache = struct {
    allocator: Allocator,
    max_bytes: usize,
    used_bytes: usize = 0,
    entry_count: usize = 0,
    map: EntryMap = .empty,
    /// Doubly-linked LRU list (`lru_head` = MRU, `lru_tail` = LRU).
    lru_head: ?*Node = null,
    lru_tail: ?*Node = null,

    // Telemetry counters
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    oversized_skips: u64 = 0,

    /// Initializes a `MediaFeatureCache` bounded by `max_bytes` host memory.
    pub fn init(allocator: Allocator, max_bytes: usize) MediaFeatureCache {
        return .{
            .allocator = allocator,
            .max_bytes = max_bytes,
        };
    }

    /// Initializes a `MediaFeatureCache` with `DEFAULT_MAX_BYTES` (512 MiB).
    pub fn initDefault(allocator: Allocator) MediaFeatureCache {
        return init(allocator, DEFAULT_MAX_BYTES);
    }

    pub fn deinit(self: *MediaFeatureCache) void {
        self.freeAllNodes();
        self.map.deinit(self.allocator);
        self.* = undefined;
    }

    /// Evicts and frees all cached entries and resets telemetry counters while preserving `max_bytes`.
    pub fn reset(self: *MediaFeatureCache) void {
        self.freeAllNodes();
        self.map.clearRetainingCapacity();
        self.used_bytes = 0;
        self.entry_count = 0;
        self.lru_head = null;
        self.lru_tail = null;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.oversized_skips = 0;
    }

    /// Computes a deterministic, domain-separated 32-byte SHA-256 `MediaCacheKey` from
    /// `(kind, payload, format, detail)` matching `radix_cache.AttachmentDigest` conventions.
    pub fn computeKey(
        kind: MediaKind,
        payload: []const u8,
        format: []const u8,
        detail: []const u8,
    ) MediaCacheKey {
        var h = Sha256.init(.{});
        h.update("muse.media.feature_cache.v1\x00");
        h.update(&[_]u8{@backingInt(kind)});
        shaUpdateLenPrefixed(&h, payload);
        shaUpdateLenPrefixed(&h, format);
        shaUpdateLenPrefixed(&h, detail);

        var out: MediaCacheKey = undefined;
        h.final(&out);
        return out;
    }

    /// Looks up cached features by `key`.
    /// On hit: promotes the entry to MRU, increments `hits`, and returns a pointer to the
    /// cache-owned `CachedMediaFeatures` (valid until evicted, overwritten, reset, or deinited).
    /// On miss: increments `misses` and returns `null`.
    pub fn get(self: *MediaFeatureCache, key: MediaCacheKey) ?*const CachedMediaFeatures {
        const node = self.map.get(key) orelse {
            self.misses += 1;
            return null;
        };
        self.lruMoveToHead(node);
        self.hits += 1;
        return &node.features;
    }

    /// Inserts or overwrites cached multimodal features under `key` (cloning `embeds_bf16` and
    /// `frame_tok_counts` into cache-owned memory).
    /// - Evicts LRU entries until `used_bytes + new_bytes <= max_bytes`.
    /// - Gracefully skips caching (without failing or evicting other entries) if `max_bytes == 0`
    ///   or `new_bytes > max_bytes`; if `key` already existed, removes the stale entry first.
    /// - Atomic on `error.OutOfMemory`: existing cache entries remain untouched if allocation fails.
    pub fn put(self: *MediaFeatureCache, key: MediaCacheKey, data: EntryInput) Allocator.Error!void {
        const expected_embeds = @as(usize, data.num_tokens) * EMBED_DIM;
        tiger.assertEq(
            usize,
            data.embeds_bf16.len,
            expected_embeds,
            "embeds_bf16.len must equal num_tokens * HIDDEN_SIZE",
        );
        if (data.frame_tok_counts.len > 0) {
            tiger.assertEq(
                usize,
                data.frame_tok_counts.len,
                @as(usize, data.frame_count),
                "frame_tok_counts.len must equal frame_count",
            );
            var sum_toks: u64 = 0;
            for (data.frame_tok_counts) |c| sum_toks += c;
            tiger.assertEq(u64, sum_toks, @as(u64, data.num_tokens), "sum(frame_tok_counts) != num_tokens");
        }

        const new_bytes = entryByteSize(data.embeds_bf16.len, data.frame_tok_counts.len);

        // Gracefully skip oversized single items (or disabled cache) without failing.
        if (self.max_bytes == 0 or new_bytes > self.max_bytes) {
            if (self.map.fetchRemove(key)) |kv| {
                self.unlinkAndDestroy(kv.value);
            }
            self.oversized_skips += 1;
            return;
        }

        // Perform all fallible allocations BEFORE mutating or evicting any existing cache state.
        const existing_present = self.map.contains(key);
        if (!existing_present) {
            try self.map.ensureUnusedCapacity(self.allocator, 1);
        }

        const owned_embeds = try self.allocator.dupe(u16, data.embeds_bf16);
        errdefer self.allocator.free(owned_embeds);

        const owned_counts: []u32 = if (data.frame_tok_counts.len > 0)
            try self.allocator.dupe(u32, data.frame_tok_counts)
        else
            &.{};
        errdefer if (owned_counts.len > 0) self.allocator.free(owned_counts);

        const owned_ts: []f64 = if (data.timestamps.len > 0)
            try self.allocator.dupe(f64, data.timestamps)
        else
            &.{};
        errdefer if (owned_ts.len > 0) self.allocator.free(owned_ts);

        const node = try self.allocator.create(Node);
        errdefer self.allocator.destroy(node);

        node.* = .{
            .key = key,
            .features = .{
                .kind = data.kind,
                .num_tokens = data.num_tokens,
                .width = data.width,
                .height = data.height,
                .frame_count = data.frame_count,
                .frame_tok_counts = owned_counts,
                .timestamps = owned_ts,
                .tokens_per_group = data.tokens_per_group,
                .embeds_bf16 = owned_embeds,
            },
            .byte_size = new_bytes,
            .prev = null,
            .next = null,
        };

        // Commit phase (infallible):
        // 1. Remove previous entry for `key` if overwriting (not counted as an LRU eviction).
        if (self.map.fetchRemove(key)) |old_kv| {
            self.unlinkAndDestroy(old_kv.value);
        }

        // 2. Evict oldest LRU entries until the new entry fits within `max_bytes`.
        while (self.used_bytes + new_bytes > self.max_bytes) {
            const victim = self.lru_tail orelse unreachable;
            const removed = self.map.remove(victim.key);
            tiger.assertAlways(removed, "LRU victim missing from MediaFeatureCache map");
            self.unlinkAndDestroy(victim);
            self.evictions += 1;
        }

        // 3. Insert new node at MRU head.
        self.map.putAssumeCapacityNoClobber(key, node);
        self.lruLinkHead(node);
        self.used_bytes += new_bytes;
        self.entry_count += 1;
    }

    /// Returns a snapshot of cache occupancy, byte usage, hits, misses, and evictions.
    pub fn stats(self: *const MediaFeatureCache) Stats {
        return .{
            .entries = self.entry_count,
            .used_bytes = self.used_bytes,
            .max_bytes = self.max_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
            .oversized_skips = self.oversized_skips,
        };
    }

    /// Exhaustive TigerStyle invariant checker (for unit tests and debug diagnostics).
    pub fn verifyInvariants(self: *const MediaFeatureCache) void {
        tiger.assertEq(usize, self.map.count(), self.entry_count, "map.count != entry_count");
        tiger.assertAlways(self.used_bytes <= self.max_bytes, "used_bytes exceeds max_bytes");

        if (self.entry_count == 0) {
            tiger.assertAlways(self.lru_head == null, "empty cache has non-null lru_head");
            tiger.assertAlways(self.lru_tail == null, "empty cache has non-null lru_tail");
            tiger.assertEq(usize, self.used_bytes, 0, "empty cache has non-zero used_bytes");
            return;
        }

        tiger.assertAlways(self.lru_head != null, "non-empty cache has null lru_head");
        tiger.assertAlways(self.lru_tail != null, "non-empty cache has null lru_tail");
        tiger.assertAlways(self.lru_head.?.prev == null, "lru_head.prev != null");
        tiger.assertAlways(self.lru_tail.?.next == null, "lru_tail.next != null");

        var fwd_count: usize = 0;
        var sum_bytes: usize = 0;
        var cur: ?*Node = self.lru_head;
        var prev: ?*Node = null;

        while (cur) |node| {
            tiger.assertAlways(fwd_count < self.entry_count, "cycle detected in MediaFeatureCache LRU forward list");
            tiger.assertAlways(node.prev == prev, "LRU prev pointer mismatch");

            const f = &node.features;
            tiger.assertEq(usize, f.embeds_bf16.len, @as(usize, f.num_tokens) * EMBED_DIM, "corrupt embeds_bf16 len");
            if (f.frame_tok_counts.len > 0) {
                tiger.assertEq(usize, f.frame_tok_counts.len, @as(usize, f.frame_count), "corrupt frame_tok_counts len");
                var tok_sum: u64 = 0;
                for (f.frame_tok_counts) |c| tok_sum += c;
                tiger.assertEq(u64, tok_sum, @as(u64, f.num_tokens), "corrupt frame_tok_counts sum");
            }
            tiger.assertEq(usize, node.byte_size, f.byteSize(), "cached node byte_size mismatch");

            const mapped = self.map.get(node.key);
            tiger.assertAlways(mapped != null and mapped.? == node, "LRU node missing from map");

            sum_bytes += node.byte_size;
            fwd_count += 1;
            prev = node;
            cur = node.next;
        }

        tiger.assertEq(usize, fwd_count, self.entry_count, "LRU forward count != entry_count");
        tiger.assertAlways(prev == self.lru_tail, "LRU forward walk did not terminate at lru_tail");
        tiger.assertEq(usize, sum_bytes, self.used_bytes, "sum(node.byte_size) != used_bytes");

        // Verify reverse walk
        var bwd_count: usize = 0;
        cur = self.lru_tail;
        var next: ?*Node = null;
        while (cur) |node| {
            tiger.assertAlways(bwd_count < self.entry_count, "cycle detected in MediaFeatureCache LRU backward list");
            tiger.assertAlways(node.next == next, "LRU next pointer mismatch");
            bwd_count += 1;
            next = node;
            cur = node.prev;
        }
        tiger.assertEq(usize, bwd_count, self.entry_count, "LRU backward count != entry_count");
        tiger.assertAlways(next == self.lru_head, "LRU backward walk did not terminate at lru_head");
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    fn destroyNode(self: *MediaFeatureCache, node: *Node) void {
        if (node.features.embeds_bf16.len > 0) {
            self.allocator.free(node.features.embeds_bf16);
        }
        if (node.features.frame_tok_counts.len > 0) {
            self.allocator.free(node.features.frame_tok_counts);
        }
        if (node.features.timestamps.len > 0) {
            self.allocator.free(node.features.timestamps);
        }
        self.allocator.destroy(node);
    }

    fn freeAllNodes(self: *MediaFeatureCache) void {
        var cur = self.lru_head;
        while (cur) |node| {
            const next = node.next;
            self.destroyNode(node);
            cur = next;
        }
    }

    fn unlinkAndDestroy(self: *MediaFeatureCache, node: *Node) void {
        self.lruUnlink(node);
        tiger.assertAlways(self.used_bytes >= node.byte_size, "used_bytes underflow");
        tiger.assertAlways(self.entry_count > 0, "entry_count underflow");
        self.used_bytes -= node.byte_size;
        self.entry_count -= 1;
        self.destroyNode(node);
    }

    fn lruLinkHead(self: *MediaFeatureCache, node: *Node) void {
        node.prev = null;
        node.next = self.lru_head;
        if (self.lru_head) |head| {
            head.prev = node;
        } else {
            self.lru_tail = node;
        }
        self.lru_head = node;
    }

    fn lruUnlink(self: *MediaFeatureCache, node: *Node) void {
        if (node.prev) |p| {
            p.next = node.next;
        } else {
            self.lru_head = node.next;
        }
        if (node.next) |n| {
            n.prev = node.prev;
        } else {
            self.lru_tail = node.prev;
        }
        node.prev = null;
        node.next = null;
    }

    fn lruMoveToHead(self: *MediaFeatureCache, node: *Node) void {
        if (self.lru_head == node) return;
        self.lruUnlink(node);
        self.lruLinkHead(node);
    }
};

// ============================================================================
// Unit Tests (CPU-only, leak-checked via std.testing.allocator)
// ============================================================================

fn makeTestEmbeds(allocator: Allocator, num_tokens: u32, tag: u16) ![]u16 {
    const buf = try allocator.alloc(u16, @as(usize, num_tokens) * EMBED_DIM);
    for (buf, 0..) |*v, i| {
        v.* = tag +% @as(u16, @truncate(i));
    }
    return buf;
}

test "SHA-256 computeKey separation across kind, payload, format, and detail" {
    const k_img_a = MediaFeatureCache.computeKey(.image, "https://example.com/a.png", "png", "high");
    const k_img_a_dup = MediaFeatureCache.computeKey(.image, "https://example.com/a.png", "png", "high");
    const k_img_b = MediaFeatureCache.computeKey(.image, "https://example.com/b.png", "png", "high");
    const k_vid_a = MediaFeatureCache.computeKey(.video, "https://example.com/a.png", "png", "high");
    const k_aud_a = MediaFeatureCache.computeKey(.audio, "https://example.com/a.png", "png", "high");
    const k_fmt_jpg = MediaFeatureCache.computeKey(.image, "https://example.com/a.png", "jpeg", "high");
    const k_det_low = MediaFeatureCache.computeKey(.image, "https://example.com/a.png", "png", "low");

    // Boundary-concatenation collision resistance: ("ab", "c", "") vs ("a", "bc", "")
    const k_split_1 = MediaFeatureCache.computeKey(.image, "ab", "c", "");
    const k_split_2 = MediaFeatureCache.computeKey(.image, "a", "bc", "");

    try std.testing.expectEqualSlices(u8, &k_img_a, &k_img_a_dup);
    try std.testing.expect(!std.mem.eql(u8, &k_img_a, &k_img_b));
    try std.testing.expect(!std.mem.eql(u8, &k_img_a, &k_vid_a));
    try std.testing.expect(!std.mem.eql(u8, &k_img_a, &k_aud_a));
    try std.testing.expect(!std.mem.eql(u8, &k_vid_a, &k_aud_a));
    try std.testing.expect(!std.mem.eql(u8, &k_img_a, &k_fmt_jpg));
    try std.testing.expect(!std.mem.eql(u8, &k_img_a, &k_det_low));
    try std.testing.expect(!std.mem.eql(u8, &k_split_1, &k_split_2));
}

test "hit/miss telemetry, MRU promotion, and strict max_bytes LRU eviction with zero leaks" {
    const allocator = std.testing.allocator;

    // Each 2-token image entry uses `2 * 8192 * 2 = 32,768` bytes (32 KiB).
    // Budget = 64 KiB -> holds at most 2 entries strictly.
    const one_entry_bytes = entryByteSize(2 * EMBED_DIM, 0);
    var cache = MediaFeatureCache.init(allocator, 2 * one_entry_bytes);
    defer cache.deinit();

    const k_a = MediaFeatureCache.computeKey(.image, "img://A", "png", "auto");
    const k_b = MediaFeatureCache.computeKey(.image, "img://B", "png", "auto");
    const k_c = MediaFeatureCache.computeKey(.image, "img://C", "png", "auto");

    const emb_a = try makeTestEmbeds(allocator, 2, 0x1000);
    defer allocator.free(emb_a);
    const emb_b = try makeTestEmbeds(allocator, 2, 0x2000);
    defer allocator.free(emb_b);
    const emb_c = try makeTestEmbeds(allocator, 2, 0x3000);
    defer allocator.free(emb_c);

    // Cold miss
    try std.testing.expectEqual(@as(?*const CachedMediaFeatures, null), cache.get(k_a));

    // Put A, then B -> cache is full (LRU order: B [MRU] -> A [LRU])
    try cache.put(k_a, .{ .kind = .image, .num_tokens = 2, .width = 512, .height = 512, .embeds_bf16 = emb_a });
    try cache.put(k_b, .{ .kind = .image, .num_tokens = 2, .width = 640, .height = 480, .embeds_bf16 = emb_b });
    cache.verifyInvariants();

    // Touch A -> promotes A to MRU, so B becomes LRU!
    const hit_a = cache.get(k_a) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(MediaKind.image, hit_a.kind);
    try std.testing.expectEqual(@as(u32, 2), hit_a.num_tokens);
    try std.testing.expectEqual(@as(u32, 512), hit_a.width);
    try std.testing.expectEqual(@as(u32, 512), hit_a.height);
    try std.testing.expectEqualSlices(u16, emb_a, hit_a.embeds_bf16);

    // Put C -> must evict B (LRU) and keep A + C!
    try cache.put(k_c, .{ .kind = .image, .num_tokens = 2, .width = 800, .height = 600, .embeds_bf16 = emb_c });
    cache.verifyInvariants();

    try std.testing.expectEqual(@as(?*const CachedMediaFeatures, null), cache.get(k_b));
    const hit_a2 = cache.get(k_a) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u16, emb_a, hit_a2.embeds_bf16);
    const hit_c = cache.get(k_c) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u16, emb_c, hit_c.embeds_bf16);

    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 2), st.entries);
    try std.testing.expectEqual(2 * one_entry_bytes, st.used_bytes);
    try std.testing.expectEqual(2 * one_entry_bytes, st.max_bytes);
    try std.testing.expectEqual(@as(u64, 3), st.hits);
    try std.testing.expectEqual(@as(u64, 2), st.misses);
    try std.testing.expectEqual(@as(u64, 1), st.evictions);
    cache.verifyInvariants();
}

test "oversized single item gracefully skipped without evicting existing entries" {
    const allocator = std.testing.allocator;

    // Cap = 2 tokens (32 KiB)
    const cap_bytes = entryByteSize(2 * EMBED_DIM, 0);
    var cache = MediaFeatureCache.init(allocator, cap_bytes);
    defer cache.deinit();

    const k_small = MediaFeatureCache.computeKey(.audio, "aud://clip.wav", "wav", "");
    const k_huge = MediaFeatureCache.computeKey(.image, "img://4k.png", "png", "high");

    const emb_small = try makeTestEmbeds(allocator, 1, 0x0A00);
    defer allocator.free(emb_small);
    const emb_huge = try makeTestEmbeds(allocator, 3, 0x0F00); // 48 KiB > 32 KiB cap
    defer allocator.free(emb_huge);

    try cache.put(k_small, .{ .kind = .audio, .num_tokens = 1, .embeds_bf16 = emb_small });
    try cache.put(k_huge, .{ .kind = .image, .num_tokens = 3, .width = 3840, .height = 2160, .embeds_bf16 = emb_huge });
    cache.verifyInvariants();

    // Oversized item was skipped (not cached), small item stayed intact with 0 evictions!
    try std.testing.expectEqual(@as(?*const CachedMediaFeatures, null), cache.get(k_huge));
    const hit_small = cache.get(k_small) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u16, emb_small, hit_small.embeds_bf16);

    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 1), st.entries);
    try std.testing.expectEqual(@as(u64, 0), st.evictions);
    try std.testing.expectEqual(@as(u64, 1), st.oversized_skips);

    // Overwriting an existing key with an oversized payload removes stale old entry safely
    try cache.put(k_small, .{ .kind = .audio, .num_tokens = 3, .embeds_bf16 = emb_huge });
    try std.testing.expectEqual(@as(?*const CachedMediaFeatures, null), cache.get(k_small));
    try std.testing.expectEqual(@as(usize, 0), cache.stats().entries);
    try std.testing.expectEqual(@as(usize, 0), cache.stats().used_bytes);
    cache.verifyInvariants();
}

test "multi-frame video frame_tok_counts fidelity and duplicate-key overwrite" {
    const allocator = std.testing.allocator;
    var cache = MediaFeatureCache.init(allocator, 4 * 1024 * 1024);
    defer cache.deinit();

    const k_vid = MediaFeatureCache.computeKey(.video, "file:///demo.mp4", "mp4", "auto");

    // First insert: 3-frame video with uneven per-frame token counts [1, 2, 1] = 4 tokens
    const counts_v1 = [_]u32{ 1, 2, 1 };
    const emb_v1 = try makeTestEmbeds(allocator, 4, 0x4100);
    defer allocator.free(emb_v1);

    try cache.put(k_vid, .{
        .kind = .video,
        .num_tokens = 4,
        .width = 1280,
        .height = 720,
        .frame_count = 3,
        .frame_tok_counts = &counts_v1,
        .embeds_bf16 = emb_v1,
    });
    cache.verifyInvariants();

    const got_v1 = cache.get(k_vid) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(MediaKind.video, got_v1.kind);
    try std.testing.expectEqual(@as(u32, 4), got_v1.num_tokens);
    try std.testing.expectEqual(@as(u32, 1280), got_v1.width);
    try std.testing.expectEqual(@as(u32, 720), got_v1.height);
    try std.testing.expectEqual(@as(u32, 3), got_v1.frame_count);
    try std.testing.expectEqualSlices(u32, &counts_v1, got_v1.frame_tok_counts);
    try std.testing.expectEqualSlices(u16, emb_v1, got_v1.embeds_bf16);
    try std.testing.expectEqual(entryByteSize(4 * EMBED_DIM, 3), cache.stats().used_bytes);

    // Duplicate-key overwrite with 2-frame video [1, 1] = 2 tokens:
    // must free old buffers (verified by testing.allocator), update used_bytes, and NOT count as eviction!
    const counts_v2 = [_]u32{ 1, 1 };
    const emb_v2 = try makeTestEmbeds(allocator, 2, 0x5200);
    defer allocator.free(emb_v2);

    try cache.put(k_vid, .{
        .kind = .video,
        .num_tokens = 2,
        .width = 640,
        .height = 360,
        .frame_count = 2,
        .frame_tok_counts = &counts_v2,
        .embeds_bf16 = emb_v2,
    });
    cache.verifyInvariants();

    const got_v2 = cache.get(k_vid) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), got_v2.num_tokens);
    try std.testing.expectEqual(@as(u32, 640), got_v2.width);
    try std.testing.expectEqual(@as(u32, 360), got_v2.height);
    try std.testing.expectEqual(@as(u32, 2), got_v2.frame_count);
    try std.testing.expectEqualSlices(u32, &counts_v2, got_v2.frame_tok_counts);
    try std.testing.expectEqualSlices(u16, emb_v2, got_v2.embeds_bf16);

    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 1), st.entries);
    try std.testing.expectEqual(entryByteSize(2 * EMBED_DIM, 2), st.used_bytes);
    try std.testing.expectEqual(@as(u64, 0), st.evictions);

    // Reset frees everything and preserves max_bytes
    cache.reset();
    try std.testing.expectEqual(@as(usize, 0), cache.stats().entries);
    try std.testing.expectEqual(@as(usize, 0), cache.stats().used_bytes);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), cache.stats().max_bytes);
    cache.verifyInvariants();
}

test "variable-sized multi-eviction and zero-capacity cache" {
    const allocator = std.testing.allocator;

    // Zero-capacity cache skips everything cleanly
    {
        var zero = MediaFeatureCache.init(allocator, 0);
        defer zero.deinit();
        const emb = try makeTestEmbeds(allocator, 1, 0x1111);
        defer allocator.free(emb);
        const k = MediaFeatureCache.computeKey(.image, "img://z", "png", "");
        try zero.put(k, .{ .kind = .image, .num_tokens = 1, .embeds_bf16 = emb });
        try std.testing.expectEqual(@as(?*const CachedMediaFeatures, null), zero.get(k));
        try std.testing.expectEqual(@as(u64, 1), zero.stats().oversized_skips);
        zero.verifyInvariants();
    }

    // Cap = 4 tokens (64 KiB): insert four 1-token entries, then one 3-token entry -> must evict 3 oldest!
    const cap = entryByteSize(4 * EMBED_DIM, 0);
    var cache = MediaFeatureCache.init(allocator, cap);
    defer cache.deinit();

    const emb1 = try makeTestEmbeds(allocator, 1, 0x0001);
    defer allocator.free(emb1);
    const emb3 = try makeTestEmbeds(allocator, 3, 0x0003);
    defer allocator.free(emb3);

    const keys = [4]MediaCacheKey{
        MediaFeatureCache.computeKey(.image, "img://0", "png", ""),
        MediaFeatureCache.computeKey(.image, "img://1", "png", ""),
        MediaFeatureCache.computeKey(.image, "img://2", "png", ""),
        MediaFeatureCache.computeKey(.image, "img://3", "png", ""),
    };
    for (keys) |k| {
        try cache.put(k, .{ .kind = .image, .num_tokens = 1, .embeds_bf16 = emb1 });
    }
    // Promote keys[0] to MRU so LRU order (oldest -> newest) is: keys[1], keys[2], keys[3], keys[0]
    try std.testing.expect(cache.get(keys[0]) != null);

    // Insert 3-token item -> must evict keys[1], keys[2], keys[3], leaving keys[0] + big!
    const k_big = MediaFeatureCache.computeKey(.image, "img://big", "png", "high");
    try cache.put(k_big, .{ .kind = .image, .num_tokens = 3, .embeds_bf16 = emb3 });
    cache.verifyInvariants();

    try std.testing.expect(cache.get(keys[1]) == null);
    try std.testing.expect(cache.get(keys[2]) == null);
    try std.testing.expect(cache.get(keys[3]) == null);
    try std.testing.expect(cache.get(keys[0]) != null);
    try std.testing.expect(cache.get(k_big) != null);

    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 2), st.entries);
    try std.testing.expectEqual(cap, st.used_bytes);
    try std.testing.expectEqual(@as(u64, 3), st.evictions);
    cache.verifyInvariants();
}
