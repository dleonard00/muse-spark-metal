//! Paged LRU Radix Prefix Tree & Physical KV Page Pool (Phase 6 Lever P6-L9).
//!
//! Architecture (TigerStyle Zig 0.17.1):
//! - Fixed 64-token (`PAGE_TOKENS`) block-paged physical KV pool (`0..num_pages - 1`).
//! - Pre-allocated node metadata, free-list, and indexed min-heap (`num_pages` upper bound):
//!   zero per-node heap allocations on match, pin, unpin, touch, or eviction.
//! - Exact collision-free `BlockKey` (`[PAGE_TOKENS]u32` + 32-byte SHA-256 `MediaPrefixKey`)
//!   indexed in a flat compact `EdgeMap` (`u32` page IDs with adapted lookup).
//! - Deterministic SHA-256 (`std.crypto.hash.sha2.Sha256`) multimodal attachment hashing
//!   binding attachment kind + payload/URI + token-span offset + format/detail hints so
//!   different images/videos/audios with identical placeholder token IDs NEVER collide,
//!   while repeated turns with the same attachment + text prefix hit cleanly.
//! - O(1) per-page reference counting (`pinPage` / `unpinPage` / `pinPages` / `unpinPages`)
//!   protecting in-flight batched sequence page tables from eviction (`error.OutOfPages`
//!   when every physical page is pinned or transitively protecting a pinned descendant).
//! - True global LRU eviction via an indexed binary min-heap over evictable unpinned leaves
//!   ordered by `(last_access_tick, page_id)`: when a leaf is evicted and its parent becomes
//!   an unpinned leaf, the parent enters the heap at its true `last_access` timestamp.

const std = @import("std");
const constants = @import("constants.zig");
const tiger = @import("tiger.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Canonical KV page granularity in tokens (power of 2).
pub const PAGE_TOKENS: usize = 64;

/// Sentinel for an absent page or virtual radix tree root.
pub const INVALID_PAGE: u32 = std.math.maxInt(u32);
pub const ROOT_NODE: u32 = std.math.maxInt(u32);
const INVALID_HEAP_IDX: u32 = std.math.maxInt(u32);

comptime {
    if (PAGE_TOKENS == 0 or (PAGE_TOKENS & (PAGE_TOKENS - 1)) != 0) {
        @compileError("PAGE_TOKENS must be a non-zero power of 2");
    }
}

pub const Error = error{
    OutOfPages,
    OutOfMemory,
    OutputBufferTooSmall,
};

// ============================================================================
// Multimodal Attachment SHA-256 Hashing (`AttachmentDigest` & `MediaPrefixKey`)
// ============================================================================

/// Normalized multimodal attachment kind (explicit stable wire tag for hashing).
pub const MediaKind = enum(u8) {
    image = 1,
    video = 2,
    audio = 3,
};

fn shaUpdateU64Le(hasher: *Sha256, val: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, val, .little);
    hasher.update(&buf);
}

fn shaUpdateLenPrefixed(hasher: *Sha256, bytes: []const u8) void {
    shaUpdateU64Le(hasher, @intCast(bytes.len));
    hasher.update(bytes);
}

fn shaUpdateOptBytes(hasher: *Sha256, opt: ?[]const u8) void {
    if (opt) |bytes| {
        hasher.update(&[_]u8{1});
        shaUpdateLenPrefixed(hasher, bytes);
    } else {
        hasher.update(&[_]u8{0});
    }
}

/// Deterministic SHA-256 fingerprint of a normalized multimodal attachment at a
/// specific token span in the expanded prompt.
pub const AttachmentDigest = struct {
    kind: MediaKind,
    /// Start token index of this attachment in the expanded token sequence.
    token_offset: usize,
    /// Number of expanded tokens occupied by this attachment (`0` => point anchor at `token_offset`).
    token_len: usize,
    /// SHA-256 digest over domain tag + kind + offset + len + payload/URI + format/detail hints.
    sha256: [Sha256.digest_length]u8,

    pub const ComputeParams = struct {
        kind: MediaKind,
        /// Normalized URI, file path, `data:<mime>;base64,...` payload, or raw encoded bytes.
        payload: []const u8,
        /// Start token index in the expanded prompt token sequence.
        token_offset: usize,
        /// Number of expanded placeholder tokens (`0` => point anchor at `token_offset`).
        token_len: usize = 0,
        /// Optional normalized format hint (e.g. `"wav"`, `"mp3"`, `"png"`).
        format: ?[]const u8 = null,
        /// Optional normalized detail hint (e.g. `"high"`, `"low"`, `"auto"`).
        detail: ?[]const u8 = null,
    };

    /// Computes a deterministic, domain-separated SHA-256 `AttachmentDigest`.
    pub fn compute(params: ComputeParams) AttachmentDigest {
        var h = Sha256.init(.{});
        h.update("muse.radix.attachment.v1\x00");
        h.update(&[_]u8{@backingInt(params.kind)});
        shaUpdateU64Le(&h, @intCast(params.token_offset));
        shaUpdateU64Le(&h, @intCast(params.token_len));
        shaUpdateLenPrefixed(&h, params.payload);
        shaUpdateOptBytes(&h, params.format);
        shaUpdateOptBytes(&h, params.detail);

        var out: [Sha256.digest_length]u8 = undefined;
        h.final(&out);
        return .{
            .kind = params.kind,
            .token_offset = params.token_offset,
            .token_len = params.token_len,
            .sha256 = out,
        };
    }

    /// Convenience constructor hashing `(kind, payload, token_offset, token_len)`.
    pub fn init(
        kind: MediaKind,
        payload: []const u8,
        token_offset: usize,
        token_len: usize,
    ) AttachmentDigest {
        return compute(.{
            .kind = kind,
            .payload = payload,
            .token_offset = token_offset,
            .token_len = token_len,
        });
    }

    /// Returns true iff this attachment's token span overlaps `[block_start, block_start + block_len)`.
    pub fn overlapsBlock(self: AttachmentDigest, block_start: usize, block_len: usize) bool {
        tiger.assertAlways(block_len > 0, "overlapsBlock requires block_len > 0");
        const block_end = std.math.add(usize, block_start, block_len) catch std.math.maxInt(usize);
        if (self.token_len == 0) {
            return self.token_offset >= block_start and self.token_offset < block_end;
        }
        const att_end = std.math.add(usize, self.token_offset, self.token_len) catch std.math.maxInt(usize);
        return self.token_offset < block_end and att_end > block_start;
    }

    pub fn eql(a: AttachmentDigest, b: AttachmentDigest) bool {
        return a.kind == b.kind and
            a.token_offset == b.token_offset and
            a.token_len == b.token_len and
            std.mem.eql(u8, &a.sha256, &b.sha256);
    }

    pub fn lessThan(a: AttachmentDigest, b: AttachmentDigest) bool {
        if (a.token_offset != b.token_offset) return a.token_offset < b.token_offset;
        if (a.token_len != b.token_len) return a.token_len < b.token_len;
        if (@backingInt(a.kind) != @backingInt(b.kind)) {
            return @backingInt(a.kind) < @backingInt(b.kind);
        }
        return std.mem.order(u8, &a.sha256, &b.sha256) == .lt;
    }

    fn feedIntoHasher(self: AttachmentDigest, h: *Sha256) void {
        h.update(&[_]u8{@backingInt(self.kind)});
        shaUpdateU64Le(h, @intCast(self.token_offset));
        shaUpdateU64Le(h, @intCast(self.token_len));
        h.update(&self.sha256);
    }
};

/// Canonical per-block (or per-sequence) multimodal overlay key bound into `BlockKey`.
pub const MediaPrefixKey = struct {
    digest: [Sha256.digest_length]u8 = @splat(0),
    has_media: bool = false,

    pub const none: MediaPrefixKey = .{};

    /// Deterministically combines all `AttachmentDigest`s overlapping `[block_start, block_start + block_len)`.
    /// Pure-text blocks (`0` overlapping attachments) return `MediaPrefixKey.none` with zero SHA-256 work.
    /// Order-independent across `attachments`, zero heap allocations.
    pub fn forBlock(
        attachments: []const AttachmentDigest,
        block_start: usize,
        block_len: usize,
    ) MediaPrefixKey {
        tiger.assertAlways(block_len > 0, "MediaPrefixKey.forBlock requires block_len > 0");
        if (attachments.len == 0) return .none;

        var stack_indices: [64]usize = undefined;
        var count: usize = 0;
        for (attachments, 0..) |att, idx| {
            if (att.overlapsBlock(block_start, block_len)) {
                if (count < stack_indices.len) {
                    stack_indices[count] = idx;
                }
                count += 1;
            }
        }
        if (count == 0) return .none;

        var h = Sha256.init(.{});
        h.update("muse.radix.block_media.v1\x00");
        shaUpdateU64Le(&h, @intCast(block_start));
        shaUpdateU64Le(&h, @intCast(block_len));
        shaUpdateU64Le(&h, @intCast(count));

        if (count == 1) {
            attachments[stack_indices[0]].feedIntoHasher(&h);
        } else if (count <= stack_indices.len) {
            // Insertion sort into canonical order so caller ordering cannot cause false misses.
            var i: usize = 1;
            while (i < count) : (i += 1) {
                const key_idx = stack_indices[i];
                var j = i;
                while (j > 0 and AttachmentDigest.lessThan(attachments[key_idx], attachments[stack_indices[j - 1]])) {
                    stack_indices[j] = stack_indices[j - 1];
                    j -= 1;
                }
                stack_indices[j] = key_idx;
            }
            for (stack_indices[0..count]) |idx| {
                attachments[idx].feedIntoHasher(&h);
            }
        } else {
            // Fallback for >64 attachments overlapping a single block: zero-alloc canonical walk.
            var emitted: usize = 0;
            var has_prev = false;
            var prev: AttachmentDigest = undefined;
            while (emitted < count) {
                var found = false;
                var best: AttachmentDigest = undefined;
                var best_mult: usize = 0;
                for (attachments) |att| {
                    if (!att.overlapsBlock(block_start, block_len)) continue;
                    if (has_prev and !AttachmentDigest.lessThan(prev, att)) continue;
                    if (!found) {
                        best = att;
                        best_mult = 1;
                        found = true;
                    } else if (AttachmentDigest.lessThan(att, best)) {
                        best = att;
                        best_mult = 1;
                    } else if (AttachmentDigest.eql(att, best)) {
                        best_mult += 1;
                    }
                }
                tiger.assertAlways(found, "canonical attachment walk lost element");
                for (0..best_mult) |_| {
                    best.feedIntoHasher(&h);
                    emitted += 1;
                }
                prev = best;
                has_prev = true;
            }
        }

        var out: [Sha256.digest_length]u8 = undefined;
        h.final(&out);
        return .{
            .digest = out,
            .has_media = true,
        };
    }

    /// Deterministically fingerprints an entire attachment list (order-independent, zero alloc).
    pub fn forSequence(attachments: []const AttachmentDigest) MediaPrefixKey {
        if (attachments.len == 0) return .none;
        return forBlock(attachments, 0, std.math.maxInt(usize));
    }

    pub fn eql(a: MediaPrefixKey, b: MediaPrefixKey) bool {
        if (a.has_media != b.has_media) return false;
        if (!a.has_media) return true;
        return std.mem.eql(u8, &a.digest, &b.digest);
    }
};

// ============================================================================
// Page-Aligned Radix Block Key (`BlockKey` / `RadixKey`)
// ============================================================================

/// Page-aligned prefix key uniquely identifying one `PAGE_TOKENS`-token KV block
/// along a radix tree path (exact 64 token IDs + optional multimodal SHA-256 overlay).
pub const BlockKey = struct {
    tokens: [PAGE_TOKENS]u32,
    media: MediaPrefixKey = .none,
    /// Precomputed 64-bit hash over `tokens` + `media` for fast edge probing.
    hash64: u64,

    pub fn init(tokens_slice: []const u32, media: MediaPrefixKey) BlockKey {
        tiger.assertEq(usize, tokens_slice.len, PAGE_TOKENS, "BlockKey requires PAGE_TOKENS tokens");
        var key: BlockKey = .{
            .tokens = undefined,
            .media = media,
            .hash64 = 0,
        };
        @memcpy(&key.tokens, tokens_slice);
        key.hash64 = computeHash64(&key.tokens, key.media);
        return key;
    }

    /// Constructs the `block_index`-th 64-token `BlockKey` from `all_tokens` and `media_digests`.
    pub fn fromRange(
        all_tokens: []const u32,
        block_index: usize,
        media_digests: []const AttachmentDigest,
    ) BlockKey {
        const start = block_index * PAGE_TOKENS;
        tiger.assertAlways(start + PAGE_TOKENS <= all_tokens.len, "BlockKey.fromRange out of bounds");
        const media = MediaPrefixKey.forBlock(media_digests, start, PAGE_TOKENS);
        return init(all_tokens[start .. start + PAGE_TOKENS], media);
    }

    pub fn eql(self: *const BlockKey, other: *const BlockKey) bool {
        if (self.hash64 != other.hash64) return false;
        if (!self.media.eql(other.media)) return false;
        return std.mem.eql(u32, &self.tokens, &other.tokens);
    }

    fn computeHash64(tokens: *const [PAGE_TOKENS]u32, media: MediaPrefixKey) u64 {
        var hasher = std.hash.Wyhash.init(0x5241_4449_5850_4147);
        hasher.update(std.mem.sliceAsBytes(tokens[0..]));
        hasher.update(&[_]u8{@intFromBool(media.has_media)});
        if (media.has_media) {
            hasher.update(&media.digest);
        }
        return hasher.final();
    }
};

/// Alias for `BlockKey`.
pub const RadixKey = BlockKey;

// ============================================================================
// Physical KV Page Pool (`PagePool`)
// ============================================================================

/// Lifecycle state of each physical KV page `0..num_pages - 1`.
pub const PageState = enum(u8) {
    /// Available on the free-list (`ref_count == 0`).
    free = 0,
    /// Allocated and pinned for an in-flight sequence, not yet attached to the radix tree (`ref_count >= 1`).
    allocated = 1,
    /// Indexed as a resident block node inside the radix prefix tree (`ref_count >= 0`).
    cached = 2,
};

/// Fixed-capacity physical page pool managing free-list allocation and per-page reference counts.
/// Pre-allocates all bookkeeping arrays up front; zero allocations after `init`.
pub const PagePool = struct {
    allocator: Allocator,
    num_pages: u32,
    free_list: []u32,
    free_count: u32,
    ref_counts: []u32,
    states: []PageState,
    pinned_pages: u32,
    unindexed_pages: u32,
    cached_pages: u32,

    pub fn init(allocator: Allocator, num_pages: u32) Allocator.Error!PagePool {
        const n: usize = @intCast(num_pages);
        const free_list = try allocator.alloc(u32, n);
        errdefer allocator.free(free_list);
        const ref_counts = try allocator.alloc(u32, n);
        errdefer allocator.free(ref_counts);
        const states = try allocator.alloc(PageState, n);
        errdefer allocator.free(states);

        var pool = PagePool{
            .allocator = allocator,
            .num_pages = num_pages,
            .free_list = free_list,
            .free_count = 0,
            .ref_counts = ref_counts,
            .states = states,
            .pinned_pages = 0,
            .unindexed_pages = 0,
            .cached_pages = 0,
        };
        pool.reset();
        return pool;
    }

    pub fn deinit(self: *PagePool) void {
        self.allocator.free(self.states);
        self.allocator.free(self.ref_counts);
        self.allocator.free(self.free_list);
        self.* = undefined;
    }

    /// Resets all pages to `.free` with deterministic ascending pop order (`0, 1, 2, ...`).
    pub fn reset(self: *PagePool) void {
        const n: usize = @intCast(self.num_pages);
        for (0..n) |i| {
            self.free_list[i] = @intCast(n - 1 - i);
            self.ref_counts[i] = 0;
            self.states[i] = .free;
        }
        self.free_count = self.num_pages;
        self.pinned_pages = 0;
        self.unindexed_pages = 0;
        self.cached_pages = 0;
    }

    /// Pops a free physical page into `.allocated` state with `ref_count = 1`.
    pub fn alloc(self: *PagePool) ?u32 {
        return self.popFree(.allocated, true);
    }

    /// Pops a free physical page into `initial_state` with optional initial pin.
    pub fn popFree(self: *PagePool, initial_state: PageState, pin_immediately: bool) ?u32 {
        tiger.assertAlways(initial_state != .free, "popFree requires non-free state");
        if (initial_state == .allocated) {
            tiger.assertAlways(pin_immediately, "allocated unindexed page must be pinned");
        }
        if (self.free_count == 0) return null;

        self.free_count -= 1;
        const page_id = self.free_list[self.free_count];
        tiger.assertAlways(page_id < self.num_pages, "corrupt page_id on free_list");
        tiger.assertAlways(self.states[page_id] == .free, "non-free page popped from free_list");
        tiger.assertEq(u32, self.ref_counts[page_id], 0, "free page had non-zero ref_count");

        self.states[page_id] = initial_state;
        switch (initial_state) {
            .allocated => self.unindexed_pages += 1,
            .cached => self.cached_pages += 1,
            .free => unreachable,
        }
        if (pin_immediately) {
            self.ref_counts[page_id] = 1;
            self.pinned_pages += 1;
        }
        return page_id;
    }

    /// Returns an unpinned non-free page to the free-list.
    pub fn pushFree(self: *PagePool, page_id: u32) void {
        tiger.assertAlways(page_id < self.num_pages, "pushFree page_id out of bounds");
        tiger.assertEq(u32, self.ref_counts[page_id], 0, "cannot free pinned page");
        tiger.assertAlways(self.free_count < self.num_pages, "free_list overflow");

        switch (self.states[page_id]) {
            .allocated => {
                tiger.assertAlways(self.unindexed_pages > 0, "unindexed_pages underflow");
                self.unindexed_pages -= 1;
            },
            .cached => {
                tiger.assertAlways(self.cached_pages > 0, "cached_pages underflow");
                self.cached_pages -= 1;
            },
            .free => tiger.assertAlways(false, "double free in PagePool"),
        }
        self.states[page_id] = .free;
        self.free_list[self.free_count] = page_id;
        self.free_count += 1;
    }

    /// Transitions a page from `.allocated` to `.cached` (preserving its `ref_count`).
    pub fn markCached(self: *PagePool, page_id: u32) void {
        tiger.assertAlways(page_id < self.num_pages, "markCached page_id out of bounds");
        tiger.assertAlways(self.states[page_id] == .allocated, "markCached requires .allocated state");
        tiger.assertAlways(self.unindexed_pages > 0, "unindexed_pages underflow");
        self.unindexed_pages -= 1;
        self.cached_pages += 1;
        self.states[page_id] = .cached;
    }

    /// Increments the reference count of a live (`.allocated` or `.cached`) page.
    pub fn pin(self: *PagePool, page_id: u32) void {
        tiger.assertAlways(page_id < self.num_pages, "pin page_id out of bounds");
        tiger.assertAlways(self.states[page_id] != .free, "cannot pin free page");
        const rc = self.ref_counts[page_id];
        tiger.assertAlways(rc < std.math.maxInt(u32), "page ref_count overflow");
        if (rc == 0) {
            self.pinned_pages += 1;
        }
        self.ref_counts[page_id] = rc + 1;
    }

    /// Decrements the reference count of a pinned page.
    /// If the page is `.allocated` (unindexed) and reaches `0`, it is immediately freed.
    /// Returns the new reference count.
    pub fn unpin(self: *PagePool, page_id: u32) u32 {
        tiger.assertAlways(page_id < self.num_pages, "unpin page_id out of bounds");
        tiger.assertAlways(self.states[page_id] != .free, "cannot unpin free page");
        const rc = self.ref_counts[page_id];
        tiger.assertAlways(rc > 0, "unpin on page with ref_count == 0");

        const new_rc = rc - 1;
        self.ref_counts[page_id] = new_rc;
        if (new_rc == 0) {
            tiger.assertAlways(self.pinned_pages > 0, "pinned_pages underflow");
            self.pinned_pages -= 1;
            if (self.states[page_id] == .allocated) {
                self.pushFree(page_id);
            }
        }
        return new_rc;
    }

    pub inline fn refCount(self: *const PagePool, page_id: u32) u32 {
        tiger.assertAlways(page_id < self.num_pages, "refCount page_id out of bounds");
        return self.ref_counts[page_id];
    }

    pub inline fn stateOf(self: *const PagePool, page_id: u32) PageState {
        tiger.assertAlways(page_id < self.num_pages, "stateOf page_id out of bounds");
        return self.states[page_id];
    }

    pub inline fn freeCount(self: *const PagePool) u32 {
        return self.free_count;
    }

    pub inline fn pinnedCount(self: *const PagePool) u32 {
        return self.pinned_pages;
    }
};

// ============================================================================
// Paged Multi-Slot LRU Radix Prefix Tree (`RadixCache`)
// ============================================================================

pub const Stats = struct {
    /// Number of `matchPrefix` calls that matched >= 1 full 64-token block.
    hits: u64 = 0,
    /// Number of `matchPrefix` calls that matched 0 blocks.
    misses: u64 = 0,
    /// Cumulative number of 64-token blocks matched across all `matchPrefix` calls.
    matched_blocks: u64 = 0,
    /// Cumulative number of tokens served from cache (`matched_blocks * PAGE_TOKENS`).
    matched_tokens: u64 = 0,
    /// Cumulative number of cached leaf pages evicted due to pool pressure.
    evictions: u64 = 0,
    /// Current number of free physical pages available without eviction.
    free_pages: u32 = 0,
    /// Current number of pinned physical pages (`ref_count > 0`).
    pinned_pages: u32 = 0,
    /// Current number of pages resident in the radix tree.
    cached_pages: u32 = 0,
    /// Current number of allocated unindexed pages (e.g. decode tail / in-flight prefill).
    unindexed_pages: u32 = 0,
    /// Current number of unpinned leaf pages eligible for LRU eviction.
    evictable_leaves: u32 = 0,
    /// Total physical page capacity of the pool.
    total_pages: u32 = 0,
};

pub const MatchResult = struct {
    /// Matched physical page IDs in prefix order (subslice of caller's `out_pages`).
    pages: []const u32,
    /// Number of matched tokens (`pages.len * PAGE_TOKENS`, strictly a multiple of `PAGE_TOKENS`).
    matched_tokens: usize,
};

pub const InsertResult = struct {
    /// Physical page IDs covering the full 64-token-aligned prefix (subslice of `out_pages` if provided).
    pages: []const u32,
    /// Total tokens indexed (`(shared_blocks + inserted_blocks) * PAGE_TOKENS`).
    inserted_tokens: usize,
    /// Leading 64-token blocks that were already cached and shared zero-copy.
    shared_blocks: usize,
    /// New 64-token blocks attached into the tree by this call.
    inserted_blocks: usize,
    /// Unpinned LRU leaf blocks evicted to make room for this call.
    evicted_blocks: usize,
};

const Node = struct {
    key: BlockKey = undefined,
    parent: u32 = ROOT_NODE,
    child_count: u32 = 0,
    last_access: u64 = 0,
    heap_idx: u32 = INVALID_HEAP_IDX,
};

inline fn mixEdgeHash(parent: u32, key_hash64: u64) u64 {
    var h = key_hash64 ^ (@as(u64, parent) *% 0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    h ^= h >> 27;
    h *%= 0x94D0_49BB_1331_11EB;
    return h ^ (h >> 31);
}

const NodeEdgeContext = struct {
    nodes: []const Node,

    pub fn hash(self: NodeEdgeContext, page_id: u32) u64 {
        const n = &self.nodes[page_id];
        return mixEdgeHash(n.parent, n.key.hash64);
    }

    pub fn eql(self: NodeEdgeContext, a: u32, b: u32) bool {
        if (a == b) return true;
        const na = &self.nodes[a];
        const nb = &self.nodes[b];
        return na.parent == nb.parent and na.key.eql(&nb.key);
    }
};

const EdgeLookup = struct {
    parent: u32,
    key: *const BlockKey,
};

const EdgeLookupAdapter = struct {
    nodes: []const Node,

    pub fn hash(_: EdgeLookupAdapter, lookup: EdgeLookup) u64 {
        return mixEdgeHash(lookup.parent, lookup.key.hash64);
    }

    pub fn eql(self: EdgeLookupAdapter, lookup: EdgeLookup, existing_page_id: u32) bool {
        const n = &self.nodes[existing_page_id];
        return n.parent == lookup.parent and n.key.eql(lookup.key);
    }
};

const EdgeMap = std.HashMapUnmanaged(u32, void, NodeEdgeContext, 80);

/// 64-token block-paged KV pool + multi-slot LRU Radix Prefix Tree supporting
/// both text tokens and SHA-256 multimodal attachment hashes.
pub const RadixCache = struct {
    allocator: Allocator,
    pool: PagePool,
    nodes: []Node,
    /// Flat edge map keyed by `(parent_page_id, BlockKey)` stored compactly as `u32` page IDs.
    edges: EdgeMap = .empty,
    /// Indexed binary min-heap of evictable unpinned leaf page IDs ordered by `(last_access, page_id)`.
    evict_heap: []u32,
    heap_len: u32 = 0,
    root_child_count: u32 = 0,
    /// Monotonically increasing logical timestamp for deterministic LRU ordering.
    access_clock: u64 = 0,

    // Cumulative telemetry counters
    hits: u64 = 0,
    misses: u64 = 0,
    matched_blocks: u64 = 0,
    matched_tokens: u64 = 0,
    evictions: u64 = 0,

    /// Initializes a `RadixCache` owning `num_pages` physical 64-token KV pages.
    pub fn init(allocator: Allocator, num_pages: u32) Allocator.Error!RadixCache {
        var pool = try PagePool.init(allocator, num_pages);
        errdefer pool.deinit();

        const n: usize = @intCast(num_pages);
        const nodes = try allocator.alloc(Node, n);
        errdefer allocator.free(nodes);
        @memset(nodes, Node{});

        const evict_heap = try allocator.alloc(u32, n);
        errdefer allocator.free(evict_heap);

        var cache = RadixCache{
            .allocator = allocator,
            .pool = pool,
            .nodes = nodes,
            .evict_heap = evict_heap,
        };
        if (num_pages > 0) {
            try cache.edges.ensureTotalCapacityContext(allocator, num_pages, cache.edgeCtx());
        }
        return cache;
    }

    pub fn deinit(self: *RadixCache) void {
        self.edges.deinit(self.allocator);
        self.allocator.free(self.evict_heap);
        self.allocator.free(self.nodes);
        self.pool.deinit();
        self.* = undefined;
    }

    /// Clears all cached prefixes and resets the pool and counters while retaining backing memory.
    pub fn reset(self: *RadixCache) void {
        self.edges.clearRetainingCapacity();
        @memset(self.nodes, Node{});
        self.pool.reset();
        self.heap_len = 0;
        self.root_child_count = 0;
        self.access_clock = 0;
        self.hits = 0;
        self.misses = 0;
        self.matched_blocks = 0;
        self.matched_tokens = 0;
        self.evictions = 0;
    }

    /// Returns a snapshot of cache hit/miss/eviction telemetry and pool utilization.
    pub fn stats(self: *const RadixCache) Stats {
        return .{
            .hits = self.hits,
            .misses = self.misses,
            .matched_blocks = self.matched_blocks,
            .matched_tokens = self.matched_tokens,
            .evictions = self.evictions,
            .free_pages = self.pool.free_count,
            .pinned_pages = self.pool.pinned_pages,
            .cached_pages = self.pool.cached_pages,
            .unindexed_pages = self.pool.unindexed_pages,
            .evictable_leaves = self.heap_len,
            .total_pages = self.pool.num_pages,
        };
    }

    /// Pins a single physical page so it (and its ancestor chain) cannot be evicted.
    pub fn pinPage(self: *RadixCache, page_id: u32) void {
        const was_unpinned = (self.pool.refCount(page_id) == 0);
        self.pool.pin(page_id);
        if (was_unpinned and self.nodes[page_id].heap_idx != INVALID_HEAP_IDX) {
            self.heapRemove(self.nodes[page_id].heap_idx);
        }
    }

    /// Unpins a single physical page.
    /// - If `.allocated` (unindexed) and `ref_count` drops to 0: returned immediately to free-list.
    /// - If `.cached`, `ref_count == 0`, and `child_count == 0`: becomes eligible for LRU eviction.
    pub fn unpinPage(self: *RadixCache, page_id: u32) void {
        const was_cached = (self.pool.stateOf(page_id) == .cached);
        const new_rc = self.pool.unpin(page_id);
        if (was_cached and new_rc == 0 and self.nodes[page_id].child_count == 0) {
            self.heapPush(page_id);
        }
    }

    /// Pins every page in an active sequence's page table.
    pub fn pinPages(self: *RadixCache, page_ids: []const u32) void {
        for (page_ids) |pid| self.pinPage(pid);
    }

    /// Unpins every page in a completed/aborted sequence's page table.
    pub fn unpinPages(self: *RadixCache, page_ids: []const u32) void {
        for (page_ids) |pid| self.unpinPage(pid);
    }

    /// Allocates one physical page for uncached prefill or decode tail storage.
    /// Pops from the free-list, or evicts the oldest unpinned LRU leaf if the pool is full.
    /// Returned page is pinned (`ref_count = 1`, `.allocated` state) until unpinned or indexed.
    pub fn allocPage(self: *RadixCache) Error!u32 {
        var ev: usize = 0;
        return self.acquireAllocatedPage(&ev);
    }

    /// Finds the longest cached 64-token-aligned prefix matching `tokens` + `media_digests`.
    /// Touches every matched block along the prefix path for LRU recency.
    /// Writes matched physical page IDs into `out_pages` (bounded by `out_pages.len`).
    pub fn matchPrefix(
        self: *RadixCache,
        tokens: []const u32,
        media_digests: []const AttachmentDigest,
        out_pages: []u32,
    ) MatchResult {
        const num_blocks = @min(tokens.len / PAGE_TOKENS, out_pages.len);
        if (num_blocks == 0) {
            self.misses += 1;
            return .{
                .pages = out_pages[0..0],
                .matched_tokens = 0,
            };
        }

        var cur: u32 = ROOT_NODE;
        var matched: usize = 0;
        var tick: u64 = 0;

        while (matched < num_blocks) : (matched += 1) {
            const key = BlockKey.fromRange(tokens, matched, media_digests);
            const child = self.findChild(cur, &key) orelse break;
            if (matched == 0) {
                tick = self.nextTick();
            }
            self.touchNode(child, tick);
            out_pages[matched] = child;
            cur = child;
        }

        if (matched == 0) {
            self.misses += 1;
        } else {
            self.hits += 1;
            self.matched_blocks += matched;
            self.matched_tokens += matched * PAGE_TOKENS;
        }

        return .{
            .pages = out_pages[0..matched],
            .matched_tokens = matched * PAGE_TOKENS,
        };
    }

    /// Convenience helper: atomically matches the longest prefix and pins every matched page.
    pub fn matchPrefixAndPin(
        self: *RadixCache,
        tokens: []const u32,
        media_digests: []const AttachmentDigest,
        out_pages: []u32,
    ) MatchResult {
        const res = self.matchPrefix(tokens, media_digests, out_pages);
        self.pinPages(res.pages);
        return res;
    }

    /// Inserts all full `PAGE_TOKENS`-token blocks of `tokens` + `media_digests` into the radix tree.
    /// Shares any already-cached leading prefix zero-copy and allocates/evicts physical pages for
    /// the uncached suffix. Atomic with respect to `error.OutOfPages`: if the pool cannot supply
    /// enough pages without evicting pinned blocks, newly attached blocks are rolled back cleanly.
    pub fn insertPrefix(
        self: *RadixCache,
        tokens: []const u32,
        media_digests: []const AttachmentDigest,
        out_pages: ?[]u32,
    ) Error!InsertResult {
        const num_blocks = tokens.len / PAGE_TOKENS;
        if (out_pages) |buf| {
            if (buf.len < num_blocks) return error.OutputBufferTooSmall;
        }
        if (num_blocks == 0) {
            return .{
                .pages = if (out_pages) |buf| buf[0..0] else &.{},
                .inserted_tokens = 0,
                .shared_blocks = 0,
                .inserted_blocks = 0,
                .evicted_blocks = 0,
            };
        }

        const tick = self.nextTick();

        // Phase 1: Walk & share any existing common prefix from ROOT_NODE.
        var cur: u32 = ROOT_NODE;
        var shared: usize = 0;
        while (shared < num_blocks) : (shared += 1) {
            const key = BlockKey.fromRange(tokens, shared, media_digests);
            const child = self.findChild(cur, &key) orelse break;
            self.touchNode(child, tick);
            if (out_pages) |buf| buf[shared] = child;
            cur = child;
        }

        if (shared == num_blocks) {
            return .{
                .pages = if (out_pages) |buf| buf[0..num_blocks] else &.{},
                .inserted_tokens = num_blocks * PAGE_TOKENS,
                .shared_blocks = shared,
                .inserted_blocks = 0,
                .evicted_blocks = 0,
            };
        }

        const needed = num_blocks - shared;

        // Pin deepest matched ancestor (`cur`) for the duration of insertion so eviction can
        // never reclaim any node along the shared prefix chain `0..shared`.
        if (cur != ROOT_NODE) self.pinPage(cur);
        defer if (cur != ROOT_NODE) self.unpinPage(cur);

        // Fast O(1) capacity pre-check before triggering any eviction.
        const max_obtainable: usize = @intCast(self.pool.num_pages - self.pool.pinned_pages);
        if (needed > max_obtainable) return error.OutOfPages;

        // Phase 2: Acquire and attach each new block while temporarily pinning it (`ref_count = 1`)
        // so later blocks in this same insert cannot evict earlier ones.
        var parent_cursor = cur;
        var attached_count: usize = 0;
        var evicted_this_call: usize = 0;

        errdefer {
            // LIFO unwind: runs BEFORE `defer unpinPage(cur)` so `cur.child_count` is restored first.
            var cursor = parent_cursor;
            var rem = attached_count;
            while (rem > 0) : (rem -= 1) {
                const prev_parent = self.detachPinnedNewLeaf(cursor);
                cursor = prev_parent;
            }
        }

        for (shared..num_blocks) |blk_idx| {
            const key = BlockKey.fromRange(tokens, blk_idx, media_digests);
            const page_id = try self.acquireAllocatedPage(&evicted_this_call);
            errdefer self.unpinPage(page_id); // Returns `.allocated` page to free-list if `attach` fails.

            try self.attachAllocatedPage(page_id, parent_cursor, key, tick);
            if (out_pages) |buf| buf[blk_idx] = page_id;
            parent_cursor = page_id;
            attached_count += 1;
        }

        // Phase 3: Release temporary pins from leaf upward so the new leaf enters `evict_heap`.
        {
            var cursor = parent_cursor;
            var rem = attached_count;
            while (rem > 0) : (rem -= 1) {
                const prev_parent = self.nodes[cursor].parent;
                self.unpinPage(cursor);
                cursor = prev_parent;
            }
        }

        return .{
            .pages = if (out_pages) |buf| buf[0..num_blocks] else &.{},
            .inserted_tokens = num_blocks * PAGE_TOKENS,
            .shared_blocks = shared,
            .inserted_blocks = attached_count,
            .evicted_blocks = evicted_this_call,
        };
    }

    /// Zero-copy indexing of caller-allocated (`.allocated`, pinned) physical KV pages into the
    /// radix tree after GPU prefill/decode completes full 64-token blocks.
    ///
    /// - `page_ids.len` must equal `tokens.len / PAGE_TOKENS`.
    /// - For blocks already present in the tree, the existing canonical cached page is shared
    ///   (written to `out_resolved_pages` if provided); the caller's duplicate page stays
    ///   `.allocated` and is freed automatically when the caller unpins it.
    /// - For uncached blocks, `page_ids[i]` (which must be in `.allocated` state) is attached
    ///   directly into the tree while preserving its active reference count (`ref_count >= 1`).
    pub fn insertPrefixWithPages(
        self: *RadixCache,
        tokens: []const u32,
        media_digests: []const AttachmentDigest,
        page_ids: []const u32,
        out_resolved_pages: ?[]u32,
    ) Error!InsertResult {
        const num_blocks = tokens.len / PAGE_TOKENS;
        tiger.assertEq(usize, page_ids.len, num_blocks, "page_ids.len must equal tokens.len / PAGE_TOKENS");
        if (out_resolved_pages) |buf| {
            if (buf.len < num_blocks) return error.OutputBufferTooSmall;
        }
        if (num_blocks == 0) {
            return .{
                .pages = if (out_resolved_pages) |buf| buf[0..0] else &.{},
                .inserted_tokens = 0,
                .shared_blocks = 0,
                .inserted_blocks = 0,
                .evicted_blocks = 0,
            };
        }

        const tick = self.nextTick();
        var cur: u32 = ROOT_NODE;
        var shared: usize = 0;
        var inserted: usize = 0;

        for (0..num_blocks) |blk_idx| {
            const key = BlockKey.fromRange(tokens, blk_idx, media_digests);
            if (self.findChild(cur, &key)) |existing| {
                self.touchNode(existing, tick);
                if (out_resolved_pages) |buf| buf[blk_idx] = existing;
                cur = existing;
                shared += 1;
            } else {
                const pid = page_ids[blk_idx];
                tiger.assertAlways(self.pool.stateOf(pid) == .allocated, "insertPrefixWithPages requires .allocated page for uncached suffix");
                try self.attachAllocatedPage(pid, cur, key, tick);
                if (out_resolved_pages) |buf| buf[blk_idx] = pid;
                cur = pid;
                inserted += 1;
            }
        }

        return .{
            .pages = if (out_resolved_pages) |buf| buf[0..num_blocks] else &.{},
            .inserted_tokens = num_blocks * PAGE_TOKENS,
            .shared_blocks = shared,
            .inserted_blocks = inserted,
            .evicted_blocks = 0,
        };
    }

    /// Manually evicts up to `count` oldest unpinned leaf pages back to the free-list.
    /// Returns the actual number of pages evicted.
    pub fn evictLeaves(self: *RadixCache, count: usize) usize {
        var evicted: usize = 0;
        while (evicted < count) {
            _ = self.evictOne() orelse break;
            evicted += 1;
        }
        return evicted;
    }

    /// Exhaustive TigerStyle invariant checker (for unit tests and debug diagnostics).
    pub fn verifyInvariants(self: *const RadixCache) void {
        const n: usize = @intCast(self.pool.num_pages);
        tiger.assertEq(
            u32,
            self.pool.free_count + self.pool.unindexed_pages + self.pool.cached_pages,
            self.pool.num_pages,
            "page conservation violated",
        );
        tiger.assertEq(usize, self.edges.count(), @intCast(self.pool.cached_pages), "edges.count != cached_pages");
        tiger.assertAlways(self.heap_len <= self.pool.cached_pages, "heap_len > cached_pages");

        // Verify free-list uniqueness & state
        var free_seen: usize = 0;
        for (self.pool.free_list[0..self.pool.free_count]) |pid| {
            tiger.assertAlways(pid < self.pool.num_pages, "free_list pid OOB");
            tiger.assertAlways(self.pool.states[pid] == .free, "free_list entry not .free");
            tiger.assertEq(u32, self.pool.ref_counts[pid], 0, "free_list entry has ref_count > 0");
            free_seen += 1;
        }
        tiger.assertEq(usize, free_seen, @intCast(self.pool.free_count), "free_list count mismatch");

        // Verify min-heap property & back-pointers
        for (0..self.heap_len) |i| {
            const idx: u32 = @intCast(i);
            const pid = self.evict_heap[i];
            tiger.assertAlways(pid < self.pool.num_pages, "heap pid OOB");
            tiger.assertEq(u32, self.nodes[pid].heap_idx, idx, "heap_idx back-pointer mismatch");
            tiger.assertAlways(self.pool.states[pid] == .cached, "heap entry not .cached");
            tiger.assertEq(u32, self.nodes[pid].child_count, 0, "heap entry not leaf");
            tiger.assertEq(u32, self.pool.ref_counts[pid], 0, "heap entry is pinned");
            if (i > 0) {
                const parent_i = (i - 1) / 2;
                const parent_pid = self.evict_heap[parent_i];
                tiger.assertAlways(!self.heapLess(pid, parent_pid), "min-heap ordering violated");
            }
        }

        // Verify per-page state, pinning, tree edges, child counts, and acyclicity
        var pinned_actual: u32 = 0;
        var cached_actual: u32 = 0;
        var unindexed_actual: u32 = 0;
        var free_actual: u32 = 0;
        var heap_members: u32 = 0;
        var child_sum: u64 = self.root_child_count;

        for (0..n) |i| {
            const pid: u32 = @intCast(i);
            const rc = self.pool.ref_counts[pid];
            if (rc > 0) pinned_actual += 1;
            const node = &self.nodes[pid];
            switch (self.pool.states[pid]) {
                .free => {
                    free_actual += 1;
                    tiger.assertEq(u32, rc, 0, "free page pinned");
                    tiger.assertEq(u32, node.child_count, 0, "free page has children");
                    tiger.assertEq(u32, node.heap_idx, INVALID_HEAP_IDX, "free page in heap");
                },
                .allocated => {
                    unindexed_actual += 1;
                    tiger.assertAlways(rc > 0, "allocated unindexed page must be pinned");
                    tiger.assertEq(u32, node.child_count, 0, "allocated page has children");
                    tiger.assertEq(u32, node.heap_idx, INVALID_HEAP_IDX, "allocated page in heap");
                },
                .cached => {
                    cached_actual += 1;
                    child_sum += node.child_count;
                    const should_be_in_heap = (node.child_count == 0 and rc == 0);
                    if (should_be_in_heap) {
                        tiger.assertAlways(node.heap_idx < self.heap_len, "unpinned cached leaf missing from heap");
                        tiger.assertEq(u32, self.evict_heap[node.heap_idx], pid, "heap slot mismatch");
                        heap_members += 1;
                    } else {
                        tiger.assertEq(u32, node.heap_idx, INVALID_HEAP_IDX, "non-evictable cached node in heap");
                    }
                    // Verify edge exists and resolves back to `pid`
                    const found = self.findChild(node.parent, &node.key);
                    tiger.assertAlways(found != null and found.? == pid, "cached node missing from EdgeMap");
                    // Verify acyclicity to root
                    var cur = node.parent;
                    var steps: u32 = 0;
                    while (cur != ROOT_NODE) {
                        tiger.assertAlways(steps < self.pool.cached_pages, "cycle detected in radix tree");
                        tiger.assertAlways(self.pool.states[cur] == .cached, "cached node has non-cached parent");
                        cur = self.nodes[cur].parent;
                        steps += 1;
                    }
                },
            }
        }

        tiger.assertEq(u32, pinned_actual, self.pool.pinned_pages, "pinned_pages count mismatch");
        tiger.assertEq(u32, cached_actual, self.pool.cached_pages, "cached_pages count mismatch");
        tiger.assertEq(u32, unindexed_actual, self.pool.unindexed_pages, "unindexed_pages count mismatch");
        tiger.assertEq(u32, free_actual, self.pool.free_count, "free_count mismatch");
        tiger.assertEq(u32, heap_members, self.heap_len, "heap member count mismatch");
        tiger.assertEq(u64, child_sum, @intCast(self.pool.cached_pages), "sum(child_count) != cached_pages");
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    inline fn edgeCtx(self: *const RadixCache) NodeEdgeContext {
        return .{ .nodes = self.nodes };
    }

    inline fn nextTick(self: *RadixCache) u64 {
        self.access_clock += 1;
        return self.access_clock;
    }

    fn findChild(self: *const RadixCache, parent: u32, key: *const BlockKey) ?u32 {
        return self.edges.getKeyAdapted(
            EdgeLookup{ .parent = parent, .key = key },
            EdgeLookupAdapter{ .nodes = self.nodes },
        );
    }

    fn touchNode(self: *RadixCache, page_id: u32, tick: u64) void {
        const node = &self.nodes[page_id];
        tiger.assertAlways(tick >= node.last_access, "access_clock went backwards");
        node.last_access = tick;
        if (node.heap_idx != INVALID_HEAP_IDX) {
            // `last_access` only increased -> priority in min-heap can only move down.
            self.heapSiftDown(node.heap_idx);
        }
    }

    fn acquireAllocatedPage(self: *RadixCache, evicted_out: *usize) Error!u32 {
        if (self.pool.alloc()) |pid| return pid;
        _ = self.evictOne() orelse return error.OutOfPages;
        evicted_out.* += 1;
        const pid = self.pool.alloc() orelse unreachable;
        return pid;
    }

    fn attachAllocatedPage(
        self: *RadixCache,
        page_id: u32,
        parent: u32,
        key: BlockKey,
        tick: u64,
    ) Allocator.Error!void {
        tiger.assertAlways(self.pool.stateOf(page_id) == .allocated, "attachAllocatedPage requires .allocated page");
        tiger.assertAlways(self.findChild(parent, &key) == null, "duplicate edge in attachAllocatedPage");

        self.nodes[page_id] = .{
            .key = key,
            .parent = parent,
            .child_count = 0,
            .last_access = tick,
            .heap_idx = INVALID_HEAP_IDX,
        };
        errdefer self.nodes[page_id] = .{};

        try self.edges.putContext(self.allocator, page_id, {}, self.edgeCtx());

        self.pool.markCached(page_id);
        if (parent == ROOT_NODE) {
            self.root_child_count += 1;
        } else {
            const pnode = &self.nodes[parent];
            if (pnode.child_count == 0 and pnode.heap_idx != INVALID_HEAP_IDX) {
                self.heapRemove(pnode.heap_idx);
            }
            pnode.child_count += 1;
        }
    }

    /// Detaches a newly-attached, temporarily pinned leaf during atomic `insertPrefix` rollback.
    fn detachPinnedNewLeaf(self: *RadixCache, page_id: u32) u32 {
        const node = &self.nodes[page_id];
        tiger.assertAlways(self.pool.stateOf(page_id) == .cached, "rollback node must be .cached");
        tiger.assertEq(u32, node.child_count, 0, "rollback node must be leaf");
        tiger.assertEq(u32, self.pool.refCount(page_id), 1, "rollback node must have temp ref_count == 1");
        tiger.assertEq(u32, node.heap_idx, INVALID_HEAP_IDX, "pinned rollback node in heap");

        const removed = self.edges.removeContext(page_id, self.edgeCtx());
        tiger.assertAlways(removed, "rollback node missing from edges");

        const parent = node.parent;
        node.* = .{};

        if (parent == ROOT_NODE) {
            tiger.assertAlways(self.root_child_count > 0, "root_child_count underflow");
            self.root_child_count -= 1;
        } else {
            tiger.assertAlways(self.nodes[parent].child_count > 0, "parent child_count underflow");
            self.nodes[parent].child_count -= 1;
        }

        const new_rc = self.pool.unpin(page_id);
        tiger.assertEq(u32, new_rc, 0, "rollback unpin should drop to 0");
        self.pool.pushFree(page_id);
        return parent;
    }

    fn evictOne(self: *RadixCache) ?u32 {
        const victim = self.heapPopMin() orelse return null;
        const node = &self.nodes[victim];
        tiger.assertAlways(self.pool.stateOf(victim) == .cached, "evict victim must be .cached");
        tiger.assertEq(u32, node.child_count, 0, "evict victim must be leaf");
        tiger.assertEq(u32, self.pool.refCount(victim), 0, "evict victim must be unpinned");

        const removed = self.edges.removeContext(victim, self.edgeCtx());
        tiger.assertAlways(removed, "evicted node missing from edges");

        const parent = node.parent;
        node.* = .{};

        if (parent == ROOT_NODE) {
            tiger.assertAlways(self.root_child_count > 0, "root_child_count underflow");
            self.root_child_count -= 1;
        } else {
            const pnode = &self.nodes[parent];
            tiger.assertAlways(pnode.child_count > 0, "parent child_count underflow");
            pnode.child_count -= 1;
            if (pnode.child_count == 0 and self.pool.refCount(parent) == 0) {
                self.heapPush(parent);
            }
        }

        self.pool.pushFree(victim);
        self.evictions += 1;
        return victim;
    }

    // ------------------------------------------------------------------------
    // Indexed Binary Min-Heap over evictable unpinned leaves
    // ------------------------------------------------------------------------

    inline fn heapLess(self: *const RadixCache, a_page: u32, b_page: u32) bool {
        const a_ts = self.nodes[a_page].last_access;
        const b_ts = self.nodes[b_page].last_access;
        if (a_ts != b_ts) return a_ts < b_ts;
        return a_page < b_page;
    }

    inline fn heapSwap(self: *RadixCache, i: u32, j: u32) void {
        const pi = self.evict_heap[i];
        const pj = self.evict_heap[j];
        self.evict_heap[i] = pj;
        self.evict_heap[j] = pi;
        self.nodes[pj].heap_idx = i;
        self.nodes[pi].heap_idx = j;
    }

    fn heapSiftUp(self: *RadixCache, start_idx: u32) void {
        var idx = start_idx;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (self.heapLess(self.evict_heap[idx], self.evict_heap[parent])) {
                self.heapSwap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn heapSiftDown(self: *RadixCache, start_idx: u32) void {
        var idx = start_idx;
        while (true) {
            const left = idx * 2 + 1;
            if (left >= self.heap_len) break;
            var smallest = left;
            const right = left + 1;
            if (right < self.heap_len and self.heapLess(self.evict_heap[right], self.evict_heap[left])) {
                smallest = right;
            }
            if (self.heapLess(self.evict_heap[smallest], self.evict_heap[idx])) {
                self.heapSwap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }

    fn heapPush(self: *RadixCache, page_id: u32) void {
        tiger.assertEq(u32, self.nodes[page_id].heap_idx, INVALID_HEAP_IDX, "page already in evict_heap");
        tiger.assertAlways(self.heap_len < self.pool.num_pages, "evict_heap overflow");
        const idx = self.heap_len;
        self.evict_heap[idx] = page_id;
        self.nodes[page_id].heap_idx = idx;
        self.heap_len += 1;
        self.heapSiftUp(idx);
    }

    fn heapRemove(self: *RadixCache, idx: u32) void {
        tiger.assertAlways(idx < self.heap_len, "heapRemove out of bounds");
        const removed = self.evict_heap[idx];
        tiger.assertEq(u32, self.nodes[removed].heap_idx, idx, "heap_idx mismatch in heapRemove");
        self.heap_len -= 1;
        self.nodes[removed].heap_idx = INVALID_HEAP_IDX;
        if (idx < self.heap_len) {
            const moved = self.evict_heap[self.heap_len];
            self.evict_heap[idx] = moved;
            self.nodes[moved].heap_idx = idx;
            self.heapSiftUp(idx);
            self.heapSiftDown(self.nodes[moved].heap_idx);
        }
    }

    fn heapPopMin(self: *RadixCache) ?u32 {
        if (self.heap_len == 0) return null;
        const min_page = self.evict_heap[0];
        self.heapRemove(0);
        return min_page;
    }
};

// ============================================================================
// Unit Tests (CPU-only, TigerStyle invariant verification)
// ============================================================================

fn fillBlock(dst: []u32, block_idx: usize, seed: u32) void {
    const base = block_idx * PAGE_TOKENS;
    for (0..PAGE_TOKENS) |i| {
        dst[base + i] = seed * 1000 + @as(u32, @intCast(i));
    }
}

test "basic insert + exact match + partial match + stats" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 16);
    defer cache.deinit();

    var seq: [3 * PAGE_TOKENS + 17]u32 = undefined;
    fillBlock(&seq, 0, 1);
    fillBlock(&seq, 1, 2);
    fillBlock(&seq, 2, 3);
    for (3 * PAGE_TOKENS..seq.len) |i| seq[i] = 9999;

    var ins_pages: [4]u32 = undefined;
    const ins = try cache.insertPrefix(&seq, &.{}, ins_pages[0..3]);
    try std.testing.expectEqual(@as(usize, 3), ins.pages.len);
    try std.testing.expectEqual(@as(usize, 3 * PAGE_TOKENS), ins.inserted_tokens);
    try std.testing.expectEqual(@as(usize, 0), ins.shared_blocks);
    try std.testing.expectEqual(@as(usize, 3), ins.inserted_blocks);
    try std.testing.expectEqual(@as(usize, 0), ins.evicted_blocks);
    cache.verifyInvariants();

    // Exact match (ignores 17 trailing sub-block tokens)
    var out_pages: [4]u32 = undefined;
    const m_exact = cache.matchPrefix(&seq, &.{}, &out_pages);
    try std.testing.expectEqual(@as(usize, 3 * PAGE_TOKENS), m_exact.matched_tokens);
    try std.testing.expectEqualSlices(u32, ins.pages, m_exact.pages);

    // Partial match: diverge at token 2 inside block 2 (offset 130) -> matches blocks 0..1 (128 tokens)
    var partial = seq;
    partial[2 * PAGE_TOKENS + 2] ^= 1;
    const m_partial = cache.matchPrefix(&partial, &.{}, &out_pages);
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), m_partial.matched_tokens);
    try std.testing.expectEqualSlices(u32, ins.pages[0..2], m_partial.pages);

    // Complete miss on block 0
    var miss_seq: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&miss_seq, 0, 77);
    fillBlock(&miss_seq, 1, 88);
    const m_miss = cache.matchPrefix(&miss_seq, &.{}, &out_pages);
    try std.testing.expectEqual(@as(usize, 0), m_miss.matched_tokens);
    try std.testing.expectEqual(@as(usize, 0), m_miss.pages.len);

    const st = cache.stats();
    try std.testing.expectEqual(@as(u64, 2), st.hits);
    try std.testing.expectEqual(@as(u64, 1), st.misses);
    try std.testing.expectEqual(@as(u64, 5), st.matched_blocks);
    try std.testing.expectEqual(@as(u64, 5 * PAGE_TOKENS), st.matched_tokens);
    try std.testing.expectEqual(@as(u64, 0), st.evictions);
    try std.testing.expectEqual(@as(u32, 13), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.pinned_pages);
    try std.testing.expectEqual(@as(u32, 3), st.cached_pages);
    try std.testing.expectEqual(@as(u32, 1), st.evictable_leaves);
    cache.verifyInvariants();
}

test "shared prefix branching across multiple conversations" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 16);
    defer cache.deinit();

    // Shared 2-block system prompt across 3 conversations
    var conv_a: [4 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&conv_a, 0, 10);
    fillBlock(&conv_a, 1, 11);
    fillBlock(&conv_a, 2, 101);
    fillBlock(&conv_a, 3, 102);

    var conv_b: [4 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&conv_b, 0, 10);
    fillBlock(&conv_b, 1, 11);
    fillBlock(&conv_b, 2, 201);
    fillBlock(&conv_b, 3, 202);

    var conv_c: [3 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&conv_c, 0, 10);
    fillBlock(&conv_c, 1, 11);
    fillBlock(&conv_c, 2, 301);

    var pages_a: [4]u32 = undefined;
    var pages_b: [4]u32 = undefined;
    var pages_c: [3]u32 = undefined;

    const r_a = try cache.insertPrefix(&conv_a, &.{}, &pages_a);
    const r_b = try cache.insertPrefix(&conv_b, &.{}, &pages_b);
    const r_c = try cache.insertPrefix(&conv_c, &.{}, &pages_c);

    try std.testing.expectEqual(@as(usize, 0), r_a.shared_blocks);
    try std.testing.expectEqual(@as(usize, 4), r_a.inserted_blocks);
    try std.testing.expectEqual(@as(usize, 2), r_b.shared_blocks);
    try std.testing.expectEqual(@as(usize, 2), r_b.inserted_blocks);
    try std.testing.expectEqual(@as(usize, 2), r_c.shared_blocks);
    try std.testing.expectEqual(@as(usize, 1), r_c.inserted_blocks);

    // Total unique pages: 2 shared + 2 (A) + 2 (B) + 1 (C) = 7
    const st = cache.stats();
    try std.testing.expectEqual(@as(u32, 7), st.cached_pages);
    try std.testing.expectEqual(@as(u32, 9), st.free_pages);
    try std.testing.expectEqual(@as(u32, 3), st.evictable_leaves);

    // Exact shared page IDs for prefix [0..2), distinct for suffixes
    try std.testing.expectEqualSlices(u32, pages_a[0..2], pages_b[0..2]);
    try std.testing.expectEqualSlices(u32, pages_a[0..2], pages_c[0..2]);
    try std.testing.expect(pages_a[2] != pages_b[2]);
    try std.testing.expect(pages_a[2] != pages_c[2]);
    try std.testing.expect(pages_b[2] != pages_c[2]);

    // All three hit full length on subsequent lookup
    var out: [4]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &pages_a, cache.matchPrefix(&conv_a, &.{}, &out).pages);
    try std.testing.expectEqualSlices(u32, &pages_b, cache.matchPrefix(&conv_b, &.{}, &out).pages);
    try std.testing.expectEqualSlices(u32, &pages_c, cache.matchPrefix(&conv_c, &.{}, &out).pages);
    cache.verifyInvariants();
}

test "LRU eviction ordering: MRU survives and oldest unpinned leaf evicted first" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 4);
    defer cache.deinit();

    // Shared root S + 3 leaves A, B, C => fills all 4 pages
    var seq_a: [2 * PAGE_TOKENS]u32 = undefined;
    var seq_b: [2 * PAGE_TOKENS]u32 = undefined;
    var seq_c: [2 * PAGE_TOKENS]u32 = undefined;
    var seq_d: [2 * PAGE_TOKENS]u32 = undefined;
    var seq_e: [2 * PAGE_TOKENS]u32 = undefined;
    for ([_]*[2 * PAGE_TOKENS]u32{ &seq_a, &seq_b, &seq_c, &seq_d, &seq_e }, 1..) |s, tag| {
        fillBlock(s, 0, 1); // shared root block S
        fillBlock(s, 1, @intCast(100 + tag));
    }

    _ = try cache.insertPrefix(&seq_a, &.{}, null); // t=1 (S, A)
    _ = try cache.insertPrefix(&seq_b, &.{}, null); // t=2 (B)
    _ = try cache.insertPrefix(&seq_c, &.{}, null); // t=3 (C)
    try std.testing.expectEqual(@as(u32, 0), cache.stats().free_pages);

    // Touch A so recency order of leaves is: B (oldest) < C < A (MRU)
    var out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens);

    // Insert D -> must evict B (oldest), keeping S, A, C
    const r_d = try cache.insertPrefix(&seq_d, &.{}, null);
    try std.testing.expectEqual(@as(usize, 1), r_d.evicted_blocks);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), cache.matchPrefix(&seq_b, &.{}, &out).matched_tokens); // B evicted, S survives
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens); // A survives (touched again)
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_d, &.{}, &out).matched_tokens); // D present
    cache.verifyInvariants();

    // Now C is oldest leaf -> inserting E must evict C while A and D survive
    const r_e = try cache.insertPrefix(&seq_e, &.{}, null);
    try std.testing.expectEqual(@as(usize, 1), r_e.evicted_blocks);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), cache.matchPrefix(&seq_c, &.{}, &out).matched_tokens); // C evicted
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens); // A still survives
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_d, &.{}, &out).matched_tokens); // D survives
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_e, &.{}, &out).matched_tokens); // E present
    try std.testing.expectEqual(@as(u64, 2), cache.stats().evictions);
    cache.verifyInvariants();
}

test "LRU parent-becomes-leaf preserves true timestamp ordering" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 4);
    defer cache.deinit();

    var seq_a: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_a, 0, 10);
    fillBlock(&seq_a, 1, 11);

    var seq_b: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_b, 0, 20);
    fillBlock(&seq_b, 1, 21);

    var seq_c: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_c, 0, 30);
    fillBlock(&seq_c, 1, 31);

    // Case 1: A inserted at t=1, B inserted at t=2. Inserting C (2 blocks) must evict A1 (t=1) then A0 (t=1), leaving B intact!
    _ = try cache.insertPrefix(&seq_a, &.{}, null);
    _ = try cache.insertPrefix(&seq_b, &.{}, null);
    const rc = try cache.insertPrefix(&seq_c, &.{}, null);
    try std.testing.expectEqual(@as(usize, 2), rc.evicted_blocks);

    var out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_b, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_c, &.{}, &out).matched_tokens);
    cache.verifyInvariants();

    // Case 2: Reset; insert A (t=1), insert B (t=2), touch ONLY A0 (t=3).
    // Inserting C (2 blocks) evicts A1 (t=1), then A0 becomes leaf with t=3 > B1(t=2),
    // so B1 (t=2) must be evicted BEFORE A0 (t=3)!
    cache.reset();
    _ = try cache.insertPrefix(&seq_a, &.{}, null);
    _ = try cache.insertPrefix(&seq_b, &.{}, null);
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(seq_a[0..PAGE_TOKENS], &.{}, out[0..1]).matched_tokens);

    _ = try cache.insertPrefix(&seq_c, &.{}, null);
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(seq_a[0..PAGE_TOKENS], &.{}, out[0..1]).matched_tokens); // A0 survived!
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&seq_b, &.{}, &out).matched_tokens); // B1 evicted, B0 survived!
    cache.verifyInvariants();
}

test "ref-counting pin protection, OutOfPages when all pinned, and unpin -> evict recovery" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 3);
    defer cache.deinit();

    var seq_a: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_a, 0, 1);
    fillBlock(&seq_a, 1, 2);

    var seq_b: [PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_b, 0, 3);

    var seq_c: [PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_c, 0, 4);

    var seq_d: [PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_d, 0, 5);

    var pages_a: [2]u32 = undefined;
    _ = try cache.insertPrefix(&seq_a, &.{}, &pages_a);
    // Double-pin A (two concurrent active requests sharing prefix A)
    cache.pinPages(&pages_a);
    cache.pinPages(&pages_a);
    try std.testing.expectEqual(@as(u32, 2), cache.stats().pinned_pages);

    var pages_b: [1]u32 = undefined;
    _ = try cache.insertPrefix(&seq_b, &.{}, &pages_b);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().free_pages);

    // Insert C: even though A is older than B, A is pinned, so B MUST be evicted!
    var pages_c: [1]u32 = undefined;
    const rc = try cache.insertPrefix(&seq_c, &.{}, &pages_c);
    try std.testing.expectEqual(@as(usize, 1), rc.evicted_blocks);
    var out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&seq_b, &.{}, &out).matched_tokens);

    // Pin C as well -> all 3 pages are now pinned!
    cache.pinPages(&pages_c);
    try std.testing.expectEqual(@as(u32, 3), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().evictable_leaves);

    // Inserting D or allocating a page MUST fail with error.OutOfPages!
    const ev_before = cache.stats().evictions;
    try std.testing.expectError(error.OutOfPages, cache.insertPrefix(&seq_d, &.{}, null));
    try std.testing.expectError(error.OutOfPages, cache.allocPage());
    try std.testing.expectEqual(ev_before, cache.stats().evictions);

    // Unpin A once (still ref_count == 1 from second active request) -> STILL OutOfPages!
    cache.unpinPages(&pages_a);
    try std.testing.expectEqual(@as(u32, 3), cache.stats().pinned_pages);
    try std.testing.expectError(error.OutOfPages, cache.insertPrefix(&seq_d, &.{}, null));
    cache.verifyInvariants();

    // Unpin A second time -> A1 becomes unpinned leaf, recovery succeeds!
    cache.unpinPages(&pages_a);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().evictable_leaves);

    const rd = try cache.insertPrefix(&seq_d, &.{}, null);
    try std.testing.expectEqual(@as(usize, 1), rd.evicted_blocks);
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&seq_d, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&seq_c, &.{}, &out).matched_tokens); // C stayed pinned!
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens); // A1 evicted, A0 survives!

    cache.unpinPages(&pages_c);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);
    cache.verifyInvariants();
}

test "atomic rollback on OutOfPages when leaf is transitively protecting unpinned ancestor" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 3);
    defer cache.deinit();

    var seq_a: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_a, 0, 1);
    fillBlock(&seq_a, 1, 2);
    var pages_a: [2]u32 = undefined;
    _ = try cache.insertPrefix(&seq_a, &.{}, &pages_a);

    // Pin ONLY the leaf pages_a[1] (so pages_a[0] has ref_count == 0 yet child_count == 1).
    // Only 1 page is free; attempting to insert a 2-block new sequence must fail atomically!
    cache.pinPage(pages_a[1]);
    defer cache.unpinPage(pages_a[1]);

    var seq_new: [2 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&seq_new, 0, 90);
    fillBlock(&seq_new, 1, 91);
    try std.testing.expectError(error.OutOfPages, cache.insertPrefix(&seq_new, &.{}, null));

    // Must not leave dangling partial block [90] in the tree; free_pages restored to 1!
    var out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&seq_new, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), cache.matchPrefix(&seq_a, &.{}, &out).matched_tokens);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().free_pages);
    cache.verifyInvariants();
}

test "multimodal SHA-256 hash separation and multi-turn hits" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 32);
    defer cache.deinit();

    // Realistic Muse-Spark prompt layout:
    // Block 0 [0..64):   pure-text system prompt
    // Block 1..2 [64..192): identical <|patch|> (200092) image placeholder tokens
    // Block 3 [192..256): turn-1 user question + assistant answer
    // Block 4 [256..320): turn-2 follow-up question
    var turn1: [4 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&turn1, 0, 50);
    @memset(turn1[PAGE_TOKENS .. 3 * PAGE_TOKENS], constants.IMAGE_TOKEN_ID);
    fillBlock(&turn1, 3, 60);

    var turn2: [5 * PAGE_TOKENS]u32 = undefined;
    @memcpy(turn2[0 .. 4 * PAGE_TOKENS], &turn1);
    fillBlock(&turn2, 4, 61);

    const img_a = [_]AttachmentDigest{
        AttachmentDigest.init(.image, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB_CAT_A", PAGE_TOKENS, 2 * PAGE_TOKENS),
    };
    const img_b = [_]AttachmentDigest{
        AttachmentDigest.init(.image, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB_DOG_B", PAGE_TOKENS, 2 * PAGE_TOKENS),
    };
    // Same payload & offset, but different media kind (.video vs .image)
    const vid_same_uri = [_]AttachmentDigest{
        AttachmentDigest.init(.video, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB_CAT_A", PAGE_TOKENS, 2 * PAGE_TOKENS),
    };
    // Same payload & kind, but shifted token offset by +1
    const img_a_shifted = [_]AttachmentDigest{
        AttachmentDigest.init(.image, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB_CAT_A", PAGE_TOKENS + 1, 2 * PAGE_TOKENS),
    };
    // Same payload & kind & offset, different detail hint ("low" vs "high")
    const img_a_low = [_]AttachmentDigest{
        AttachmentDigest.compute(.{
            .kind = .image,
            .payload = "https://example.com/chart.png",
            .token_offset = PAGE_TOKENS,
            .token_len = 2 * PAGE_TOKENS,
            .detail = "low",
        }),
    };
    const img_a_high = [_]AttachmentDigest{
        AttachmentDigest.compute(.{
            .kind = .image,
            .payload = "https://example.com/chart.png",
            .token_offset = PAGE_TOKENS,
            .token_len = 2 * PAGE_TOKENS,
            .detail = "high",
        }),
    };

    var pages_t1: [4]u32 = undefined;
    _ = try cache.insertPrefix(&turn1, &img_a, &pages_t1);

    var out: [5]u32 = undefined;

    // 1. Repeated turn with SAME image A + extended Turn 2 text MUST HIT all 4 blocks (256 tokens)!
    const hit_t2 = cache.matchPrefix(&turn2, &img_a, &out);
    try std.testing.expectEqual(@as(usize, 4 * PAGE_TOKENS), hit_t2.matched_tokens);
    try std.testing.expectEqualSlices(u32, &pages_t1, hit_t2.pages);

    // 2. Identical placeholder tokens with DIFFERENT image B MUST diverge at Block 1 (only pure-text Block 0 shared)!
    const miss_img_b = cache.matchPrefix(&turn1, &img_b, &out);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), miss_img_b.matched_tokens);
    try std.testing.expectEqual(pages_t1[0], miss_img_b.pages[0]);

    // 3. Same tokens with NO media attachment MUST also diverge at Block 1!
    const miss_no_media = cache.matchPrefix(&turn1, &.{}, &out);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), miss_no_media.matched_tokens);

    // 4. Different MediaKind (.video vs .image) with identical payload MUST diverge at Block 1!
    const miss_kind = cache.matchPrefix(&turn1, &vid_same_uri, &out);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), miss_kind.matched_tokens);

    // 5. Shifted token offset MUST diverge at Block 1!
    const miss_shift = cache.matchPrefix(&turn1, &img_a_shifted, &out);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), miss_shift.matched_tokens);

    // 6. Detail hint ("low" vs "high") MUST separate cleanly!
    _ = try cache.insertPrefix(&turn1, &img_a_low, null);
    const miss_detail = cache.matchPrefix(&turn1, &img_a_high, &out);
    try std.testing.expectEqual(@as(usize, 1 * PAGE_TOKENS), miss_detail.matched_tokens);

    // 7. Insert Image B alongside Image A: Block 0 shared, Blocks 1..3 independent branches!
    var pages_b: [4]u32 = undefined;
    const ins_b = try cache.insertPrefix(&turn1, &img_b, &pages_b);
    try std.testing.expectEqual(@as(usize, 1), ins_b.shared_blocks);
    try std.testing.expectEqual(@as(usize, 3), ins_b.inserted_blocks);
    try std.testing.expectEqual(pages_t1[0], pages_b[0]);
    try std.testing.expect(pages_t1[1] != pages_b[1]);
    try std.testing.expect(pages_t1[3] != pages_b[3]);

    // Both Image A and Image B now hit their own respective branches!
    try std.testing.expectEqualSlices(u32, &pages_t1, cache.matchPrefix(&turn1, &img_a, &out).pages);
    try std.testing.expectEqualSlices(u32, &pages_b, cache.matchPrefix(&turn1, &img_b, &out).pages);

    // 8. Multiple attachments overlapping the same 64-token block are order-independent!
    var mixed_blk: [PAGE_TOKENS]u32 = undefined;
    @memset(mixed_blk[0..32], constants.IMAGE_TOKEN_ID);
    @memset(mixed_blk[32..64], constants.AUDIO_TOKEN_ID);
    const att_img = AttachmentDigest.init(.image, "img://1", 0, 32);
    const att_aud = AttachmentDigest.compute(.{
        .kind = .audio,
        .payload = "aud://clip.wav",
        .token_offset = 32,
        .token_len = 32,
        .format = "wav",
    });
    const order_12 = [_]AttachmentDigest{ att_img, att_aud };
    const order_21 = [_]AttachmentDigest{ att_aud, att_img };
    var p_mix: [1]u32 = undefined;
    _ = try cache.insertPrefix(&mixed_blk, &order_12, &p_mix);
    const hit_reordered = cache.matchPrefix(&mixed_blk, &order_21, out[0..1]);
    try std.testing.expectEqual(@as(usize, PAGE_TOKENS), hit_reordered.matched_tokens);
    try std.testing.expectEqual(p_mix[0], hit_reordered.pages[0]);

    cache.verifyInvariants();
}

test "edge cases: empty input, < 64 tokens, capacity = 1, capacity = 0" {
    const allocator = std.testing.allocator;

    // Capacity = 1
    {
        var cache = try RadixCache.init(allocator, 1);
        defer cache.deinit();

        var out: [4]u32 = undefined;

        // Empty input
        const m_empty = cache.matchPrefix(&.{}, &.{}, &out);
        try std.testing.expectEqual(@as(usize, 0), m_empty.matched_tokens);
        const i_empty = try cache.insertPrefix(&.{}, &.{}, &out);
        try std.testing.expectEqual(@as(usize, 0), i_empty.inserted_tokens);
        try std.testing.expectEqual(@as(u32, 1), cache.stats().free_pages);

        // < PAGE_TOKENS (63 tokens)
        var short_toks: [PAGE_TOKENS - 1]u32 = undefined;
        for (&short_toks, 0..) |*t, i| t.* = @intCast(i + 1);
        try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&short_toks, &.{}, &out).matched_tokens);
        try std.testing.expectEqual(@as(usize, 0), (try cache.insertPrefix(&short_toks, &.{}, &out)).inserted_tokens);
        try std.testing.expectEqual(@as(u32, 1), cache.stats().free_pages);

        // Exactly 1 block fits
        var b1: [PAGE_TOKENS]u32 = undefined;
        var b2: [PAGE_TOKENS]u32 = undefined;
        var b3: [PAGE_TOKENS]u32 = undefined;
        fillBlock(&b1, 0, 1);
        fillBlock(&b2, 0, 2);
        fillBlock(&b3, 0, 3);

        var p1: [1]u32 = undefined;
        _ = try cache.insertPrefix(&b1, &.{}, &p1);
        try std.testing.expectEqual(@as(u32, 0), p1[0]);
        try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&b1, &.{}, &out).matched_tokens);

        // Inserting b2 evicts b1 and reuses physical page 0
        var p2: [1]u32 = undefined;
        const r2 = try cache.insertPrefix(&b2, &.{}, &p2);
        try std.testing.expectEqual(@as(usize, 1), r2.evicted_blocks);
        try std.testing.expectEqual(@as(u32, 0), p2[0]);
        try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&b1, &.{}, &out).matched_tokens);
        try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&b2, &.{}, &out).matched_tokens);

        // Pin b2 -> inserting b3 fails with OutOfPages
        cache.pinPage(p2[0]);
        try std.testing.expectError(error.OutOfPages, cache.insertPrefix(&b3, &.{}, null));
        cache.unpinPage(p2[0]);

        // Unpinned -> inserting 2-block sequence fails cleanly with OutOfPages without evicting b2!
        var two_blk: [2 * PAGE_TOKENS]u32 = undefined;
        fillBlock(&two_blk, 0, 9);
        fillBlock(&two_blk, 1, 10);
        try std.testing.expectError(error.OutOfPages, cache.insertPrefix(&two_blk, &.{}, null));
        try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&b2, &.{}, &out).matched_tokens);

        // Unpinned -> inserting 1-block b3 succeeds
        _ = try cache.insertPrefix(&b3, &.{}, null);
        try std.testing.expectEqual(@as(usize, PAGE_TOKENS), cache.matchPrefix(&b3, &.{}, &out).matched_tokens);
        cache.verifyInvariants();
    }

    // Capacity = 0
    {
        var cache0 = try RadixCache.init(allocator, 0);
        defer cache0.deinit();

        var b1: [PAGE_TOKENS]u32 = undefined;
        fillBlock(&b1, 0, 1);
        var out: [1]u32 = undefined;
        try std.testing.expectEqual(@as(usize, 0), cache0.matchPrefix(&b1, &.{}, &out).matched_tokens);
        try std.testing.expectError(error.OutOfPages, cache0.insertPrefix(&b1, &.{}, null));
        try std.testing.expectEqual(@as(usize, 0), (try cache0.insertPrefix(b1[0..10], &.{}, null)).inserted_tokens);
        cache0.verifyInvariants();
    }
}

test "zero-copy allocPage + insertPrefixWithPages + unindexed tail lifecycle" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 6);
    defer cache.deinit();

    var prompt: [3 * PAGE_TOKENS]u32 = undefined;
    fillBlock(&prompt, 0, 10);
    fillBlock(&prompt, 1, 11);
    fillBlock(&prompt, 2, 12);

    // Request 1 allocates 3 pages + 1 unindexed decode tail page
    const p0 = try cache.allocPage();
    const p1 = try cache.allocPage();
    const p2 = try cache.allocPage();
    const tail = try cache.allocPage();
    try std.testing.expectEqual(@as(u32, 4), cache.stats().unindexed_pages);
    try std.testing.expectEqual(@as(u32, 4), cache.stats().pinned_pages);

    // Commit full 3-block prefix zero-copy while keeping all 3 pages pinned
    var resolved: [3]u32 = undefined;
    const ins = try cache.insertPrefixWithPages(&prompt, &.{}, &.{ p0, p1, p2 }, &resolved);
    try std.testing.expectEqual(@as(usize, 0), ins.shared_blocks);
    try std.testing.expectEqual(@as(usize, 3), ins.inserted_blocks);
    try std.testing.expectEqualSlices(u32, &.{ p0, p1, p2 }, &resolved);
    try std.testing.expectEqual(@as(u32, 3), cache.stats().cached_pages);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().unindexed_pages);
    cache.verifyInvariants();

    // Request 2 matches & pins [p0, p1], allocates a duplicate page for block 2, and commits
    var r2_pages: [3]u32 = undefined;
    const m2 = cache.matchPrefixAndPin(prompt[0 .. 2 * PAGE_TOKENS], &.{}, r2_pages[0..2]);
    try std.testing.expectEqual(@as(usize, 2 * PAGE_TOKENS), m2.matched_tokens);
    r2_pages[2] = try cache.allocPage(); // duplicate compute raced with Request 1

    var r2_resolved: [3]u32 = undefined;
    const ins2 = try cache.insertPrefixWithPages(&prompt, &.{}, &r2_pages, &r2_resolved);
    try std.testing.expectEqual(@as(usize, 3), ins2.shared_blocks);
    try std.testing.expectEqual(@as(usize, 0), ins2.inserted_blocks);
    try std.testing.expectEqual(p2, r2_resolved[2]); // canonical cached page returned

    // Unpinning Request 2's duplicate unindexed page frees it back to free-list immediately!
    cache.unpinPages(&r2_pages);
    // Unpinning Request 1's decode tail frees it back to free-list immediately; cached pages become evictable!
    cache.unpinPage(tail);
    cache.unpinPages(&.{ p0, p1, p2 });

    const st = cache.stats();
    try std.testing.expectEqual(@as(u32, 3), st.cached_pages);
    try std.testing.expectEqual(@as(u32, 0), st.unindexed_pages);
    try std.testing.expectEqual(@as(u32, 0), st.pinned_pages);
    try std.testing.expectEqual(@as(u32, 3), st.free_pages);
    cache.verifyInvariants();
}

test "randomized stress test across interleaved sessions, pinning, eviction, and media" {
    const allocator = std.testing.allocator;
    var cache = try RadixCache.init(allocator, 12);
    defer cache.deinit();

    var prng = std.Random.DefaultPrng.init(0xC0FF_EE42_1234_5678);
    const rng = prng.random();

    const ActiveSlot = struct {
        pages: [4]u32 = undefined,
        len: usize = 0,
    };
    var slots: [3]ActiveSlot = @splat(.{});

    const payloads = [_][]const u8{
        "img://alpha",
        "img://beta",
        "vid://gamma",
        "aud://delta",
    };

    for (0..400) |_| {
        const op = rng.uintLessThan(u8, 10);
        const slot_idx = rng.uintLessThan(usize, slots.len);

        if (op < 3 and slots[slot_idx].len > 0) {
            // Release active pinned slot
            cache.unpinPages(slots[slot_idx].pages[0..slots[slot_idx].len]);
            slots[slot_idx].len = 0;
        } else {
            const n_blocks: usize = 1 + rng.uintLessThan(usize, 4);
            var toks: [4 * PAGE_TOKENS]u32 = undefined;
            // Small vocabulary of block seeds so prefixes frequently share & branch
            fillBlock(&toks, 0, rng.uintLessThan(u32, 3));
            for (1..n_blocks) |b| {
                fillBlock(&toks, b, 10 + rng.uintLessThan(u32, 5));
            }
            var media_buf: [1]AttachmentDigest = undefined;
            const media: []const AttachmentDigest = if (rng.boolean()) blk: {
                const p_idx = rng.uintLessThan(usize, payloads.len);
                const kind: MediaKind = switch (p_idx) {
                    0, 1 => .image,
                    2 => .video,
                    else => .audio,
                };
                media_buf[0] = AttachmentDigest.init(kind, payloads[p_idx], 0, PAGE_TOKENS);
                break :blk &media_buf;
            } else &.{};

            var out: [4]u32 = undefined;
            const m = cache.matchPrefix(toks[0 .. n_blocks * PAGE_TOKENS], media, &out);
            try std.testing.expectEqual(@as(usize, 0), m.matched_tokens % PAGE_TOKENS);

            if (op >= 5) {
                if (cache.insertPrefix(toks[0 .. n_blocks * PAGE_TOKENS], media, out[0..n_blocks])) |ins| {
                    if (slots[slot_idx].len == 0 and ins.pages.len > 0 and rng.boolean()) {
                        @memcpy(slots[slot_idx].pages[0..ins.pages.len], ins.pages);
                        slots[slot_idx].len = ins.pages.len;
                        cache.pinPages(ins.pages);
                    }
                } else |err| {
                    try std.testing.expectEqual(error.OutOfPages, err);
                }
            }
        }
        cache.verifyInvariants();
    }

    for (&slots) |*s| {
        if (s.len > 0) {
            cache.unpinPages(s.pages[0..s.len]);
            s.len = 0;
        }
    }
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);
    cache.verifyInvariants();
}
