//! Paged LRU Draft KV Cache Mirror & Physical Page Pool (Phase 7A Track 2).
//!
//! Architecture (TigerStyle Zig 0.17.1):
//! - Fixed 64-token (`DRAFT_PAGE_TOKENS`) physical draft KV page pool (`0..num_draft_pages - 1`),
//!   defaulting to `DEFAULT_MAX_DRAFT_PAGES = 1024` (64K tokens of 5-layer DFlash2 KV = 640 MiB/Mac).
//! - Mirrors `RadixCache`'s target physical `page_id`s via an O(1) `target_page_id -> draft_page_id`
//!   hash map paired with a pre-allocated doubly-linked LRU eviction list over `0..num_draft_pages - 1`.
//! - Zero heap allocations after `init`: all slot metadata, free-list entries, and hash map capacity
//!   are pre-allocated up front.
//! - O(1) per-page reference counting (`pin` / `unpin` / `pinPages` / `unpinPages`) protecting pages
//!   currently being copied into or restored from the GPU draft KV pool from premature eviction.
//! - Exact 2,048-token sliding-window restore planner (`lookupRestorePlan`) supporting both full-window
//!   restores (`< 2K` and `> 2K` prefixes) and O(N) partial prefix fallback when older blocks are evicted.
//! - Coherent target eviction invalidation (`invalidateTargetPage`) with safe deferred reclamation
//!   (`.detached` state) if a target page is invalidated while a draft page is temporarily pinned.

const std = @import("std");
const constants = @import("constants.zig");
const radix_cache = @import("radix_cache.zig");
const tiger = @import("tiger.zig");

const Allocator = std.mem.Allocator;

/// Canonical draft KV page granularity in tokens (matches `radix_cache.PAGE_TOKENS = 64`).
pub const DRAFT_PAGE_TOKENS: usize = radix_cache.PAGE_TOKENS;

/// Default physical draft page pool capacity (`1024 * 64 = 65,536` tokens = `640 MiB/Mac` for DFlash2).
pub const DEFAULT_MAX_DRAFT_PAGES: u32 = 1024;

/// Default DFlash2 sliding window size in tokens (`2,048` = 32 draft pages).
pub const DEFAULT_DRAFT_SWA_WINDOW: usize = constants.SLIDING_WINDOW;

/// Sentinel for an absent page or doubly-linked list terminator.
pub const INVALID_PAGE: u32 = std.math.maxInt(u32);

comptime {
    if (DRAFT_PAGE_TOKENS != 64) {
        @compileError("DRAFT_PAGE_TOKENS must equal 64");
    }
    if (DRAFT_PAGE_TOKENS == 0 or (DRAFT_PAGE_TOKENS & (DRAFT_PAGE_TOKENS - 1)) != 0) {
        @compileError("DRAFT_PAGE_TOKENS must be a non-zero power of 2");
    }
}

pub const Error = error{
    OutOfPages,
    OutOfMemory,
};

/// Result of `storeMapping(target_page_id)`.
pub const StoreOp = struct {
    /// Physical draft KV page ID in `0..num_draft_pages - 1`.
    draft_page_id: u32,
    /// True iff `target_page_id` was already mapped (LRU touched; caller skips redundant GPU copy).
    already_present: bool,
    /// Target page ID evicted from `draft_page_id` to satisfy this store, or `null` if taken from free-list.
    evicted_target_page: ?u32,
};

/// Result of `lookupRestorePlan(...)`.
pub const RestorePlan = struct {
    /// True iff a contiguous valid draft SWA window was found, touched, pinned, and written to `out_draft_pages`.
    ok: bool = false,
    /// True iff `ok` and `end_tok == hit_toks` (no fallback truncation needed).
    full_hit: bool = false,
    /// Starting block index in `target_pages` (`start_tok / DRAFT_PAGE_TOKENS`).
    start_block: usize = 0,
    /// Inclusive start token offset of the restored draft SWA window (`start_block * 64`).
    start_tok: usize = 0,
    /// Exclusive end token offset of the restored draft SWA window (`<= hit_toks`).
    end_tok: usize = 0,
    /// Number of 64-token draft pages written into `out_draft_pages` (`(end_tok - start_tok) / 64`).
    num_blocks: usize = 0,
    /// Subslice of caller's `out_draft_pages[0..num_blocks]` containing pinned draft page IDs in block order.
    draft_pages: []const u32 = &.{},
};

/// Telemetry and utilization snapshot for `RadixDraftCache`.
pub const Stats = struct {
    /// New `target_page_id -> draft_page_id` mappings stored.
    stores: u64 = 0,
    /// `storeMapping` calls deduplicated because `target_page_id` was already cached.
    store_dedup_hits: u64 = 0,
    /// `lookupRestorePlan` calls achieving a full restore up to `hit_toks`.
    full_hits: u64 = 0,
    /// `lookupRestorePlan` calls succeeding via partial prefix fallback (`end_tok < hit_toks`).
    partial_hits: u64 = 0,
    /// `lookupRestorePlan` calls finding no restorable draft window.
    misses: u64 = 0,
    /// Cumulative 64-token draft pages scheduled for restore.
    restored_blocks: u64 = 0,
    /// Cumulative draft tokens scheduled for restore (`restored_blocks * DRAFT_PAGE_TOKENS`).
    restored_tokens: u64 = 0,
    /// Cumulative draft pages evicted via LRU.
    evictions: u64 = 0,
    /// Cumulative draft mappings invalidated due to target `RadixCache` eviction.
    invalidations: u64 = 0,
    /// Currently free physical draft pages.
    free_pages: u32 = 0,
    /// Currently cached mapped draft pages.
    cached_pages: u32 = 0,
    /// Currently pinned draft pages (`ref_count > 0`, across `.cached` and `.detached`).
    pinned_pages: u32 = 0,
    /// Currently invalidated-while-pinned pages awaiting final `unpin` to return to free-list.
    detached_pages: u32 = 0,
    /// Total physical draft page pool capacity.
    total_pages: u32 = 0,
};

const SlotState = enum(u8) {
    /// Available on `free_list` (`ref_count == 0`, not in map, not in LRU list).
    free = 0,
    /// Mapped in `target_to_draft` and linked in the doubly-linked LRU list (`ref_count >= 0`).
    cached = 1,
    /// Invalidated while pinned (`ref_count >= 1`, not in map, not in LRU list); freed on last `unpin`.
    detached = 2,
};

const DraftSlot = struct {
    state: SlotState = .free,
    target_page_id: u32 = INVALID_PAGE,
    ref_count: u32 = 0,
    /// Doubly-linked LRU pointers (`lru_head` = MRU, `lru_tail` = LRU).
    lru_prev: u32 = INVALID_PAGE,
    lru_next: u32 = INVALID_PAGE,
    in_lru: bool = false,
};

/// 64-token paged draft KV mirror tracking `target_page_id -> draft_page_id` with
/// O(1) lookup, doubly-linked LRU eviction, pin ref-counting, and SWA restore planning.
pub const RadixDraftCache = struct {
    allocator: Allocator,
    num_draft_pages: u32,
    slots: []DraftSlot,
    free_list: []u32,
    free_count: u32 = 0,
    cached_pages: u32 = 0,
    pinned_pages: u32 = 0,
    detached_pages: u32 = 0,

    /// O(1) mapping `target_page_id -> draft_page_id` (pre-allocated to `num_draft_pages`).
    target_to_draft: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    /// Doubly-linked LRU list over all `.cached` draft pages (`lru_head` = MRU, `lru_tail` = LRU).
    lru_head: u32 = INVALID_PAGE,
    lru_tail: u32 = INVALID_PAGE,
    lru_count: u32 = 0,

    // Telemetry counters
    stores: u64 = 0,
    store_dedup_hits: u64 = 0,
    full_hits: u64 = 0,
    partial_hits: u64 = 0,
    misses: u64 = 0,
    restored_blocks: u64 = 0,
    restored_tokens: u64 = 0,
    evictions: u64 = 0,
    invalidations: u64 = 0,

    /// Initializes a `RadixDraftCache` managing `max_pages` physical 64-token draft KV pages.
    pub fn init(allocator: Allocator, max_pages: u32) Allocator.Error!RadixDraftCache {
        const n: usize = @intCast(max_pages);
        const slots = try allocator.alloc(DraftSlot, n);
        errdefer allocator.free(slots);
        const free_list = try allocator.alloc(u32, n);
        errdefer allocator.free(free_list);

        var cache = RadixDraftCache{
            .allocator = allocator,
            .num_draft_pages = max_pages,
            .slots = slots,
            .free_list = free_list,
        };
        if (max_pages > 0) {
            try cache.target_to_draft.ensureTotalCapacity(allocator, max_pages);
        }
        cache.reset();
        return cache;
    }

    /// Initializes a `RadixDraftCache` with `DEFAULT_MAX_DRAFT_PAGES` (1024 pages = 64K tokens).
    pub fn initDefault(allocator: Allocator) Allocator.Error!RadixDraftCache {
        return init(allocator, DEFAULT_MAX_DRAFT_PAGES);
    }

    pub fn deinit(self: *RadixDraftCache) void {
        self.target_to_draft.deinit(self.allocator);
        self.allocator.free(self.free_list);
        self.allocator.free(self.slots);
        self.* = undefined;
    }

    /// Resets all mappings, pins, LRU list, free-list, and telemetry while retaining backing memory.
    pub fn reset(self: *RadixDraftCache) void {
        self.target_to_draft.clearRetainingCapacity();
        const n: usize = @intCast(self.num_draft_pages);
        for (0..n) |i| {
            self.slots[i] = .{};
            // Deterministic ascending allocation order: `0, 1, 2, ...`
            self.free_list[i] = @intCast(n - 1 - i);
        }
        self.free_count = self.num_draft_pages;
        self.cached_pages = 0;
        self.pinned_pages = 0;
        self.detached_pages = 0;
        self.lru_head = INVALID_PAGE;
        self.lru_tail = INVALID_PAGE;
        self.lru_count = 0;

        self.stores = 0;
        self.store_dedup_hits = 0;
        self.full_hits = 0;
        self.partial_hits = 0;
        self.misses = 0;
        self.restored_blocks = 0;
        self.restored_tokens = 0;
        self.evictions = 0;
        self.invalidations = 0;
    }

    /// Returns a snapshot of telemetry counters and pool utilization.
    pub fn stats(self: *const RadixDraftCache) Stats {
        return .{
            .stores = self.stores,
            .store_dedup_hits = self.store_dedup_hits,
            .full_hits = self.full_hits,
            .partial_hits = self.partial_hits,
            .misses = self.misses,
            .restored_blocks = self.restored_blocks,
            .restored_tokens = self.restored_tokens,
            .evictions = self.evictions,
            .invalidations = self.invalidations,
            .free_pages = self.free_count,
            .cached_pages = self.cached_pages,
            .pinned_pages = self.pinned_pages,
            .detached_pages = self.detached_pages,
            .total_pages = self.num_draft_pages,
        };
    }

    /// Read-only O(1) lookup of the draft page mapped to `target_page_id` (does not modify LRU).
    pub fn lookupDraftPage(self: *const RadixDraftCache, target_page_id: u32) ?u32 {
        return self.target_to_draft.get(target_page_id);
    }

    /// Returns the current pin reference count of `draft_page_id`.
    pub inline fn refCount(self: *const RadixDraftCache, draft_page_id: u32) u32 {
        tiger.assertAlways(draft_page_id < self.num_draft_pages, "refCount draft_page_id OOB");
        return self.slots[draft_page_id].ref_count;
    }

    /// Increments the pin reference count of a live (`.cached` or `.detached`) draft page so it
    /// cannot be evicted while being copied into or restored from the GPU draft KV pool.
    pub fn pin(self: *RadixDraftCache, draft_page_id: u32) void {
        tiger.assertAlways(draft_page_id < self.num_draft_pages, "pin draft_page_id OOB");
        const slot = &self.slots[draft_page_id];
        tiger.assertAlways(slot.state != .free, "cannot pin free draft page");
        tiger.assertAlways(slot.ref_count < std.math.maxInt(u32), "draft page ref_count overflow");
        if (slot.ref_count == 0) {
            self.pinned_pages += 1;
        }
        slot.ref_count += 1;
    }

    /// Decrements the pin reference count of a pinned draft page.
    /// If the page was invalidated while pinned (`.detached`) and its ref-count reaches 0,
    /// it is immediately reclaimed to the free-list.
    pub fn unpin(self: *RadixDraftCache, draft_page_id: u32) void {
        tiger.assertAlways(draft_page_id < self.num_draft_pages, "unpin draft_page_id OOB");
        const slot = &self.slots[draft_page_id];
        tiger.assertAlways(slot.state != .free, "cannot unpin free draft page");
        tiger.assertAlways(slot.ref_count > 0, "unpin on draft page with ref_count == 0");

        slot.ref_count -= 1;
        if (slot.ref_count == 0) {
            tiger.assertAlways(self.pinned_pages > 0, "pinned_pages underflow");
            self.pinned_pages -= 1;
            if (slot.state == .detached) {
                tiger.assertAlways(self.detached_pages > 0, "detached_pages underflow");
                self.detached_pages -= 1;
                slot.* = .{};
                self.pushFree(draft_page_id);
            }
        }
    }

    /// Pins every draft page in `draft_page_ids`.
    pub fn pinPages(self: *RadixDraftCache, draft_page_ids: []const u32) void {
        for (draft_page_ids) |dp| self.pin(dp);
    }

    /// Unpins every draft page in `draft_page_ids`.
    pub fn unpinPages(self: *RadixDraftCache, draft_page_ids: []const u32) void {
        for (draft_page_ids) |dp| self.unpin(dp);
    }

    /// Maps `target_page_id` to a physical `draft_page_id` in `0..num_draft_pages - 1`.
    /// - If `target_page_id` is already mapped: touches LRU (moves to MRU) and returns
    ///   `already_present = true` so the engine skips any redundant GPU copy.
    /// - Otherwise allocates a free draft page or evicts the oldest unpinned LRU draft page,
    ///   records the new mapping at MRU, and returns `already_present = false`.
    /// - Returns `error.OutOfPages` if the pool is full and every resident draft page is pinned.
    pub fn storeMapping(self: *RadixDraftCache, target_page_id: u32) Error!StoreOp {
        tiger.assertAlways(target_page_id != INVALID_PAGE, "storeMapping requires valid target_page_id");

        if (self.target_to_draft.get(target_page_id)) |existing_draft| {
            tiger.assertAlways(existing_draft < self.num_draft_pages, "corrupt draft_page_id in map");
            const slot = &self.slots[existing_draft];
            tiger.assertAlways(slot.state == .cached, "mapped draft page not .cached");
            tiger.assertEq(u32, slot.target_page_id, target_page_id, "draft slot target mismatch");
            self.lruMoveToHead(existing_draft);
            self.store_dedup_hits += 1;
            return .{
                .draft_page_id = existing_draft,
                .already_present = true,
                .evicted_target_page = null,
            };
        }

        if (self.num_draft_pages == 0) return error.OutOfPages;

        var evicted_target: ?u32 = null;
        const draft_id: u32 = if (self.popFree()) |free_id|
            free_id
        else blk: {
            // Fast O(1) check: if all cached pages are pinned, no eviction is possible.
            const pinned_cached = self.pinned_pages - self.detached_pages;
            if (pinned_cached >= self.cached_pages) return error.OutOfPages;

            const victim = self.findOldestUnpinned() orelse return error.OutOfPages;
            const victim_slot = &self.slots[victim];
            tiger.assertAlways(victim_slot.state == .cached, "eviction victim not .cached");
            tiger.assertEq(u32, victim_slot.ref_count, 0, "eviction victim is pinned");
            const old_target = victim_slot.target_page_id;
            tiger.assertAlways(old_target != INVALID_PAGE, "eviction victim had INVALID target_page_id");

            const removed = self.target_to_draft.remove(old_target);
            tiger.assertAlways(removed, "eviction victim missing from target_to_draft");
            self.lruUnlink(victim);
            tiger.assertAlways(self.cached_pages > 0, "cached_pages underflow on eviction");
            self.cached_pages -= 1;
            victim_slot.* = .{};
            self.evictions += 1;
            evicted_target = old_target;
            break :blk victim;
        };

        // Map capacity was pre-reserved to `num_draft_pages`, so insertion cannot fail.
        self.target_to_draft.putAssumeCapacityNoClobber(target_page_id, draft_id);
        self.slots[draft_id] = .{
            .state = .cached,
            .target_page_id = target_page_id,
            .ref_count = 0,
            .lru_prev = INVALID_PAGE,
            .lru_next = INVALID_PAGE,
            .in_lru = false,
        };
        self.cached_pages += 1;
        self.lruLinkHead(draft_id);
        self.stores += 1;

        return .{
            .draft_page_id = draft_id,
            .already_present = false,
            .evicted_target_page = evicted_target,
        };
    }

    /// Convenience helper: stores (or deduplicates) `target_page_id` and atomically pins the
    /// returned `draft_page_id` so it stays protected while the caller copies GPU KV into it.
    pub fn storeMappingAndPin(self: *RadixDraftCache, target_page_id: u32) Error!StoreOp {
        const op = try self.storeMapping(target_page_id);
        self.pin(op.draft_page_id);
        return op;
    }

    /// Plans a lossless draft SWA ring restore for `target_pages` covering `[0 .. hit_toks)`.
    ///
    /// - Requires `hit_toks == target_pages.len * DRAFT_PAGE_TOKENS` and `draft_swa_window > 0`.
    /// - For a candidate prefix of `end_blocks` blocks (`end_tok = end_blocks * 64`), the required
    ///   trailing SWA window is `[start_block .. end_blocks)` where:
    ///     `start_block = if (end_tok > draft_swa_window) (end_tok - draft_swa_window) / 64 else 0`.
    /// - First checks `end_blocks = target_pages.len` (full hit). If any block in its trailing SWA
    ///   window is absent, falls back in O(N) total probes to the largest `end_blocks < target_pages.len`
    ///   whose trailing SWA window IS completely intact in `RadixDraftCache`.
    /// - On success (`ok = true`), touches (moves to MRU) and pins every page in the restored window,
    ///   and writes their `draft_page_id`s in ascending block order into `out_draft_pages[0..num_blocks]`.
    ///   The caller MUST call `unpinPages(plan.draft_pages)` once the GPU restore finishes.
    pub fn lookupRestorePlan(
        self: *RadixDraftCache,
        target_pages: []const u32,
        hit_toks: usize,
        draft_swa_window: usize,
        out_draft_pages: []u32,
    ) RestorePlan {
        tiger.assertEq(
            usize,
            hit_toks,
            target_pages.len * DRAFT_PAGE_TOKENS,
            "hit_toks must equal target_pages.len * DRAFT_PAGE_TOKENS",
        );
        tiger.assertAlways(draft_swa_window > 0, "draft_swa_window must be > 0");

        if (target_pages.len == 0 or out_draft_pages.len == 0) {
            self.misses += 1;
            return .{ .draft_pages = out_draft_pages[0..0] };
        }

        // O(N) backward search with jump-past-missing optimization:
        // If block `m` inside `[sb .. end_blocks)` is missing, then for every `e'` in `(m .. end_blocks]`,
        // `windowStartBlock(e') <= sb <= m < e'`, so `e'` also contains `m` and cannot succeed.
        // Jumping `end_blocks = m` ensures every index in `0..target_pages.len` is probed at most once.
        var end_blocks: usize = target_pages.len;
        while (end_blocks > 0) {
            const sb = windowStartBlock(end_blocks, draft_swa_window);
            const needed = end_blocks - sb;

            if (needed > out_draft_pages.len) {
                // Only possible if caller supplied a buffer smaller than `ceil(draft_swa_window / 64)`.
                end_blocks -= 1;
                continue;
            }

            var missing_idx: ?usize = null;
            var scan = end_blocks;
            while (scan > sb) {
                scan -= 1;
                if (self.target_to_draft.get(target_pages[scan]) == null) {
                    missing_idx = scan;
                    break;
                }
            }

            if (missing_idx) |m| {
                end_blocks = m;
                continue;
            }

            // All blocks in `[sb .. end_blocks)` exist! Touch (MRU), pin, and emit in ascending order.
            for (0..needed) |i| {
                const target_pid = target_pages[sb + i];
                const draft_id = self.target_to_draft.get(target_pid).?;
                tiger.assertAlways(draft_id < self.num_draft_pages, "corrupt draft_id in lookupRestorePlan");
                tiger.assertAlways(self.slots[draft_id].state == .cached, "restored draft page not .cached");
                self.lruMoveToHead(draft_id);
                self.pin(draft_id);
                out_draft_pages[i] = draft_id;
            }

            const end_tok = end_blocks * DRAFT_PAGE_TOKENS;
            const full_hit = (end_blocks == target_pages.len);
            if (full_hit) {
                self.full_hits += 1;
            } else {
                self.partial_hits += 1;
            }
            self.restored_blocks += needed;
            self.restored_tokens += needed * DRAFT_PAGE_TOKENS;

            return .{
                .ok = true,
                .full_hit = full_hit,
                .start_block = sb,
                .start_tok = sb * DRAFT_PAGE_TOKENS,
                .end_tok = end_tok,
                .num_blocks = needed,
                .draft_pages = out_draft_pages[0..needed],
            };
        }

        self.misses += 1;
        return .{ .draft_pages = out_draft_pages[0..0] };
    }

    /// Invalidates any draft KV mapping mirroring `target_page_id` (called whenever `RadixCache`
    /// evicts `target_page_id` so the target and draft caches remain 100% coherent).
    /// - If the draft page is unpinned (`ref_count == 0`), it is returned to the free-list immediately.
    /// - If currently pinned (`ref_count > 0`), it is unmapped from `target_to_draft` and transitioned
    ///   to `.detached` so no future lookup can see stale KV, and freed automatically on its final `unpin`.
    pub fn invalidateTargetPage(self: *RadixDraftCache, target_page_id: u32) void {
        const kv = self.target_to_draft.fetchRemove(target_page_id) orelse return;
        const draft_id = kv.value;
        tiger.assertAlways(draft_id < self.num_draft_pages, "corrupt draft_id in invalidateTargetPage");
        const slot = &self.slots[draft_id];
        tiger.assertAlways(slot.state == .cached, "invalidated draft slot not .cached");
        tiger.assertEq(u32, slot.target_page_id, target_page_id, "invalidated slot target mismatch");

        self.lruUnlink(draft_id);
        tiger.assertAlways(self.cached_pages > 0, "cached_pages underflow in invalidateTargetPage");
        self.cached_pages -= 1;
        self.invalidations += 1;

        if (slot.ref_count == 0) {
            slot.* = .{};
            self.pushFree(draft_id);
        } else {
            slot.state = .detached;
            slot.target_page_id = INVALID_PAGE;
            self.detached_pages += 1;
        }
    }

    /// Exhaustive TigerStyle invariant checker (for unit tests and debug diagnostics).
    pub fn verifyInvariants(self: *const RadixDraftCache) void {
        const n: usize = @intCast(self.num_draft_pages);
        tiger.assertEq(
            u32,
            self.free_count + self.cached_pages + self.detached_pages,
            self.num_draft_pages,
            "draft page conservation violated",
        );
        tiger.assertEq(usize, self.target_to_draft.count(), @intCast(self.cached_pages), "map count != cached_pages");
        tiger.assertEq(u32, self.lru_count, self.cached_pages, "lru_count != cached_pages");
        tiger.assertAlways(self.pinned_pages >= self.detached_pages, "pinned_pages < detached_pages");
        tiger.assertAlways(self.pinned_pages <= self.cached_pages + self.detached_pages, "pinned_pages > live pages");

        // Verify free-list entries
        for (self.free_list[0..self.free_count]) |pid| {
            tiger.assertAlways(pid < self.num_draft_pages, "free_list pid OOB");
            const s = &self.slots[pid];
            tiger.assertAlways(s.state == .free, "free_list entry not .free");
            tiger.assertEq(u32, s.ref_count, 0, "free_list entry pinned");
            tiger.assertEq(u32, s.target_page_id, INVALID_PAGE, "free_list entry has target_page_id");
            tiger.assertAlways(!s.in_lru, "free_list entry in LRU");
        }

        // Verify doubly-linked LRU forward & backward integrity
        if (self.lru_count == 0) {
            tiger.assertEq(u32, self.lru_head, INVALID_PAGE, "empty LRU has non-null head");
            tiger.assertEq(u32, self.lru_tail, INVALID_PAGE, "empty LRU has non-null tail");
        } else {
            tiger.assertAlways(self.lru_head < self.num_draft_pages, "lru_head OOB");
            tiger.assertAlways(self.lru_tail < self.num_draft_pages, "lru_tail OOB");
            tiger.assertEq(u32, self.slots[self.lru_head].lru_prev, INVALID_PAGE, "lru_head has prev");
            tiger.assertEq(u32, self.slots[self.lru_tail].lru_next, INVALID_PAGE, "lru_tail has next");

            var fwd_steps: u32 = 0;
            var cur = self.lru_head;
            var prev: u32 = INVALID_PAGE;
            while (cur != INVALID_PAGE) {
                tiger.assertAlways(fwd_steps < self.lru_count, "cycle in LRU forward links");
                tiger.assertAlways(cur < self.num_draft_pages, "LRU forward pid OOB");
                const s = &self.slots[cur];
                tiger.assertAlways(s.state == .cached, "LRU member not .cached");
                tiger.assertAlways(s.in_lru, "LRU member missing in_lru flag");
                tiger.assertEq(u32, s.lru_prev, prev, "LRU prev back-pointer mismatch");
                prev = cur;
                cur = s.lru_next;
                fwd_steps += 1;
            }
            tiger.assertEq(u32, fwd_steps, self.lru_count, "LRU forward count mismatch");
            tiger.assertEq(u32, prev, self.lru_tail, "LRU forward walk did not end at lru_tail");

            var bwd_steps: u32 = 0;
            cur = self.lru_tail;
            var next: u32 = INVALID_PAGE;
            while (cur != INVALID_PAGE) {
                tiger.assertAlways(bwd_steps < self.lru_count, "cycle in LRU backward links");
                tiger.assertAlways(cur < self.num_draft_pages, "LRU backward pid OOB");
                const s = &self.slots[cur];
                tiger.assertEq(u32, s.lru_next, next, "LRU next back-pointer mismatch");
                next = cur;
                cur = s.lru_prev;
                bwd_steps += 1;
            }
            tiger.assertEq(u32, bwd_steps, self.lru_count, "LRU backward count mismatch");
            tiger.assertEq(u32, next, self.lru_head, "LRU backward walk did not end at lru_head");
        }

        // Verify per-slot consistency and bidirectional map consistency
        var free_actual: u32 = 0;
        var cached_actual: u32 = 0;
        var detached_actual: u32 = 0;
        var pinned_actual: u32 = 0;

        for (0..n) |i| {
            const draft_id: u32 = @intCast(i);
            const s = &self.slots[draft_id];
            if (s.ref_count > 0) pinned_actual += 1;
            switch (s.state) {
                .free => {
                    free_actual += 1;
                    tiger.assertEq(u32, s.ref_count, 0, "free slot pinned");
                    tiger.assertEq(u32, s.target_page_id, INVALID_PAGE, "free slot has target_page_id");
                    tiger.assertAlways(!s.in_lru, "free slot marked in_lru");
                    tiger.assertEq(u32, s.lru_prev, INVALID_PAGE, "free slot has lru_prev");
                    tiger.assertEq(u32, s.lru_next, INVALID_PAGE, "free slot has lru_next");
                },
                .cached => {
                    cached_actual += 1;
                    tiger.assertAlways(s.target_page_id != INVALID_PAGE, "cached slot has INVALID target_page_id");
                    tiger.assertAlways(s.in_lru, "cached slot missing from LRU");
                    const mapped = self.target_to_draft.get(s.target_page_id);
                    tiger.assertAlways(mapped != null and mapped.? == draft_id, "cached slot missing from map");
                },
                .detached => {
                    detached_actual += 1;
                    tiger.assertAlways(s.ref_count > 0, "detached slot must be pinned");
                    tiger.assertEq(u32, s.target_page_id, INVALID_PAGE, "detached slot has target_page_id");
                    tiger.assertAlways(!s.in_lru, "detached slot in LRU");
                    tiger.assertEq(u32, s.lru_prev, INVALID_PAGE, "detached slot has lru_prev");
                    tiger.assertEq(u32, s.lru_next, INVALID_PAGE, "detached slot has lru_next");
                },
            }
        }

        tiger.assertEq(u32, free_actual, self.free_count, "free_count mismatch");
        tiger.assertEq(u32, cached_actual, self.cached_pages, "cached_pages mismatch");
        tiger.assertEq(u32, detached_actual, self.detached_pages, "detached_pages mismatch");
        tiger.assertEq(u32, pinned_actual, self.pinned_pages, "pinned_pages mismatch");
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    inline fn windowStartBlock(end_blocks: usize, draft_swa_window: usize) usize {
        const end_tok = end_blocks * DRAFT_PAGE_TOKENS;
        return if (end_tok > draft_swa_window)
            (end_tok - draft_swa_window) / DRAFT_PAGE_TOKENS
        else
            0;
    }

    fn popFree(self: *RadixDraftCache) ?u32 {
        if (self.free_count == 0) return null;
        self.free_count -= 1;
        const pid = self.free_list[self.free_count];
        tiger.assertAlways(pid < self.num_draft_pages, "corrupt pid on draft free_list");
        tiger.assertAlways(self.slots[pid].state == .free, "non-free slot on draft free_list");
        return pid;
    }

    fn pushFree(self: *RadixDraftCache, draft_id: u32) void {
        tiger.assertAlways(draft_id < self.num_draft_pages, "pushFree draft_id OOB");
        tiger.assertAlways(self.free_count < self.num_draft_pages, "draft free_list overflow");
        tiger.assertAlways(self.slots[draft_id].state == .free, "pushFree requires .free slot");
        self.free_list[self.free_count] = draft_id;
        self.free_count += 1;
    }

    fn findOldestUnpinned(self: *const RadixDraftCache) ?u32 {
        var cur = self.lru_tail;
        while (cur != INVALID_PAGE) {
            if (self.slots[cur].ref_count == 0) return cur;
            cur = self.slots[cur].lru_prev;
        }
        return null;
    }

    fn lruLinkHead(self: *RadixDraftCache, draft_id: u32) void {
        const slot = &self.slots[draft_id];
        tiger.assertAlways(!slot.in_lru, "lruLinkHead on node already in LRU");
        slot.lru_prev = INVALID_PAGE;
        slot.lru_next = self.lru_head;
        if (self.lru_head != INVALID_PAGE) {
            self.slots[self.lru_head].lru_prev = draft_id;
        } else {
            self.lru_tail = draft_id;
        }
        self.lru_head = draft_id;
        slot.in_lru = true;
        self.lru_count += 1;
    }

    fn lruUnlink(self: *RadixDraftCache, draft_id: u32) void {
        const slot = &self.slots[draft_id];
        tiger.assertAlways(slot.in_lru, "lruUnlink on node not in LRU");
        tiger.assertAlways(self.lru_count > 0, "lru_count underflow");

        const prev = slot.lru_prev;
        const next = slot.lru_next;
        if (prev != INVALID_PAGE) {
            self.slots[prev].lru_next = next;
        } else {
            self.lru_head = next;
        }
        if (next != INVALID_PAGE) {
            self.slots[next].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }
        slot.lru_prev = INVALID_PAGE;
        slot.lru_next = INVALID_PAGE;
        slot.in_lru = false;
        self.lru_count -= 1;
    }

    fn lruMoveToHead(self: *RadixDraftCache, draft_id: u32) void {
        tiger.assertAlways(self.slots[draft_id].in_lru, "lruMoveToHead on node not in LRU");
        if (self.lru_head == draft_id) return;
        self.lruUnlink(draft_id);
        self.lruLinkHead(draft_id);
    }
};

// ============================================================================
// Unit Tests (CPU-only, TigerStyle invariant verification)
// ============================================================================

test "storeMapping allocation, deduplication, and zero redundant copy" {
    const allocator = std.testing.allocator;
    var cache = try RadixDraftCache.init(allocator, 8);
    defer cache.deinit();

    const op0 = try cache.storeMapping(100);
    try std.testing.expectEqual(@as(u32, 0), op0.draft_page_id);
    try std.testing.expect(!op0.already_present);
    try std.testing.expectEqual(@as(?u32, null), op0.evicted_target_page);

    const op1 = try cache.storeMapping(200);
    try std.testing.expectEqual(@as(u32, 1), op1.draft_page_id);
    try std.testing.expect(!op1.already_present);
    try std.testing.expectEqual(@as(?u32, null), op1.evicted_target_page);

    // Duplicate store for target 100 -> returns same draft page with already_present = true
    const op0_dup = try cache.storeMapping(100);
    try std.testing.expectEqual(op0.draft_page_id, op0_dup.draft_page_id);
    try std.testing.expect(op0_dup.already_present);
    try std.testing.expectEqual(@as(?u32, null), op0_dup.evicted_target_page);

    // Target 100 was touched to MRU head; target 200 is now LRU tail
    try std.testing.expectEqual(op0.draft_page_id, cache.lru_head);
    try std.testing.expectEqual(op1.draft_page_id, cache.lru_tail);

    const st = cache.stats();
    try std.testing.expectEqual(@as(u64, 2), st.stores);
    try std.testing.expectEqual(@as(u64, 1), st.store_dedup_hits);
    try std.testing.expectEqual(@as(u32, 2), st.cached_pages);
    try std.testing.expectEqual(@as(u32, 6), st.free_pages);
    cache.verifyInvariants();
}

test "lookupRestorePlan full hit for < 2K and > 2K SWA windows" {
    const allocator = std.testing.allocator;
    var cache = try RadixDraftCache.init(allocator, 128);
    defer cache.deinit();

    // Case 1: Prefix shorter than 2,048-token SWA window (10 blocks = 640 tokens)
    var short_targets: [10]u32 = undefined;
    var short_expected_draft: [10]u32 = undefined;
    for (0..10) |i| {
        const tpid: u32 = @intCast(500 + i);
        short_targets[i] = tpid;
        short_expected_draft[i] = (try cache.storeMapping(tpid)).draft_page_id;
    }

    var out_buf: [64]u32 = undefined;
    const short_plan = cache.lookupRestorePlan(&short_targets, 10 * DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out_buf);
    try std.testing.expect(short_plan.ok);
    try std.testing.expect(short_plan.full_hit);
    try std.testing.expectEqual(@as(usize, 0), short_plan.start_block);
    try std.testing.expectEqual(@as(usize, 0), short_plan.start_tok);
    try std.testing.expectEqual(@as(usize, 640), short_plan.end_tok);
    try std.testing.expectEqual(@as(usize, 10), short_plan.num_blocks);
    try std.testing.expectEqualSlices(u32, &short_expected_draft, short_plan.draft_pages);
    try std.testing.expectEqual(@as(u32, 10), cache.stats().pinned_pages);
    cache.verifyInvariants();

    cache.unpinPages(short_plan.draft_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);

    // Case 2: Prefix longer than 2,048-token SWA window (50 blocks = 3,200 tokens).
    // Trailing SWA window is blocks [18..50) = 32 blocks (tokens [1152..3200)).
    // Intentionally omit blocks [0..18) from RadixDraftCache to verify they are NOT required!
    var long_targets: [50]u32 = undefined;
    var long_expected_draft: [32]u32 = undefined;
    for (0..50) |i| {
        long_targets[i] = @intCast(1000 + i);
    }
    for (18..50) |i| {
        long_expected_draft[i - 18] = (try cache.storeMapping(long_targets[i])).draft_page_id;
    }

    const long_plan = cache.lookupRestorePlan(&long_targets, 50 * DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out_buf);
    try std.testing.expect(long_plan.ok);
    try std.testing.expect(long_plan.full_hit);
    try std.testing.expectEqual(@as(usize, 18), long_plan.start_block);
    try std.testing.expectEqual(@as(usize, 18 * DRAFT_PAGE_TOKENS), long_plan.start_tok);
    try std.testing.expectEqual(@as(usize, 50 * DRAFT_PAGE_TOKENS), long_plan.end_tok);
    try std.testing.expectEqual(@as(usize, 32), long_plan.num_blocks);
    try std.testing.expectEqualSlices(u32, &long_expected_draft, long_plan.draft_pages);
    try std.testing.expectEqual(@as(u32, 32), cache.stats().pinned_pages);
    cache.verifyInvariants();

    cache.unpinPages(long_plan.draft_pages);
    const st = cache.stats();
    try std.testing.expectEqual(@as(u64, 2), st.full_hits);
    try std.testing.expectEqual(@as(u64, 0), st.partial_hits);
    try std.testing.expectEqual(@as(u64, 0), st.misses);
    try std.testing.expectEqual(@as(u64, 42), st.restored_blocks);
    try std.testing.expectEqual(@as(u64, 42 * DRAFT_PAGE_TOKENS), st.restored_tokens);
    cache.verifyInvariants();
}

test "lookupRestorePlan partial fallback when an interior or tail page is evicted" {
    const allocator = std.testing.allocator;
    var cache = try RadixDraftCache.init(allocator, 128);
    defer cache.deinit();

    // Populate a 50-block sequence (3,200 tokens)
    var targets: [50]u32 = undefined;
    var draft_ids: [50]u32 = undefined;
    for (0..50) |i| {
        targets[i] = @intCast(2000 + i);
        draft_ids[i] = (try cache.storeMapping(targets[i])).draft_page_id;
    }

    // Subcase A: Evict/invalidate block 48 -> full window [18..50) fails;
    // falls back to end_blocks = 48 (end_tok = 3072) with intact window [16..48) (32 blocks)!
    cache.invalidateTargetPage(targets[48]);
    var out: [64]u32 = undefined;
    const p_a = cache.lookupRestorePlan(&targets, 50 * DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out);
    try std.testing.expect(p_a.ok);
    try std.testing.expect(!p_a.full_hit);
    try std.testing.expectEqual(@as(usize, 16), p_a.start_block);
    try std.testing.expectEqual(@as(usize, 16 * DRAFT_PAGE_TOKENS), p_a.start_tok);
    try std.testing.expectEqual(@as(usize, 48 * DRAFT_PAGE_TOKENS), p_a.end_tok);
    try std.testing.expectEqual(@as(usize, 32), p_a.num_blocks);
    try std.testing.expectEqualSlices(u32, draft_ids[16..48], p_a.draft_pages);
    cache.unpinPages(p_a.draft_pages);
    cache.verifyInvariants();

    // Subcase B: Also invalidate block 25 -> longest valid prefix falls back to [0..25) (25 blocks < 2K)!
    cache.invalidateTargetPage(targets[25]);
    const p_b = cache.lookupRestorePlan(&targets, 50 * DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out);
    try std.testing.expect(p_b.ok);
    try std.testing.expect(!p_b.full_hit);
    try std.testing.expectEqual(@as(usize, 0), p_b.start_block);
    try std.testing.expectEqual(@as(usize, 0), p_b.start_tok);
    try std.testing.expectEqual(@as(usize, 25 * DRAFT_PAGE_TOKENS), p_b.end_tok);
    try std.testing.expectEqual(@as(usize, 25), p_b.num_blocks);
    try std.testing.expectEqualSlices(u32, draft_ids[0..25], p_b.draft_pages);
    cache.unpinPages(p_b.draft_pages);
    cache.verifyInvariants();

    // Subcase C: Invalidate block 0 on a short 10-block prefix -> no valid window at all -> miss!
    cache.invalidateTargetPage(targets[0]);
    const p_c = cache.lookupRestorePlan(targets[0..10], 10 * DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out);
    try std.testing.expect(!p_c.ok);
    try std.testing.expect(!p_c.full_hit);
    try std.testing.expectEqual(@as(usize, 0), p_c.num_blocks);
    try std.testing.expectEqual(@as(usize, 0), p_c.end_tok);

    const st = cache.stats();
    try std.testing.expectEqual(@as(u64, 0), st.full_hits);
    try std.testing.expectEqual(@as(u64, 2), st.partial_hits);
    try std.testing.expectEqual(@as(u64, 1), st.misses);
    cache.verifyInvariants();
}

test "LRU eviction respects pin ref-counts and returns OutOfPages when all pinned" {
    const allocator = std.testing.allocator;
    var cache = try RadixDraftCache.init(allocator, 3);
    defer cache.deinit();

    // Fill all 3 draft pages: LRU order tail->head is [10, 20, 30]
    const op10 = try cache.storeMapping(10);
    const op20 = try cache.storeMapping(20);
    const op30 = try cache.storeMapping(30);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().free_pages);

    // Double-pin oldest page (10): must NOT be evicted even though it is at lru_tail!
    cache.pin(op10.draft_page_id);
    cache.pin(op10.draft_page_id);
    try std.testing.expectEqual(@as(u32, 2), cache.refCount(op10.draft_page_id));

    // Store 40 -> must skip pinned 10 and evict 20!
    const op40 = try cache.storeMapping(40);
    try std.testing.expect(!op40.already_present);
    try std.testing.expectEqual(@as(?u32, 20), op40.evicted_target_page);
    try std.testing.expectEqual(op20.draft_page_id, op40.draft_page_id);
    try std.testing.expectEqual(@as(?u32, null), cache.lookupDraftPage(20));
    try std.testing.expectEqual(@as(?u32, op10.draft_page_id), cache.lookupDraftPage(10));
    cache.verifyInvariants();

    // Pin 30 and 40 -> all 3 draft pages are pinned -> storing 50 MUST fail with OutOfPages!
    cache.pin(op30.draft_page_id);
    cache.pin(op40.draft_page_id);
    try std.testing.expectError(error.OutOfPages, cache.storeMapping(50));

    // Unpin 10 once (still ref_count == 1) -> STILL OutOfPages!
    cache.unpin(op10.draft_page_id);
    try std.testing.expectEqual(@as(u32, 1), cache.refCount(op10.draft_page_id));
    try std.testing.expectError(error.OutOfPages, cache.storeMapping(50));
    cache.verifyInvariants();

    // Unpin 10 second time -> ref_count == 0 -> 10 (still oldest at lru_tail) is evicted for 50!
    cache.unpin(op10.draft_page_id);
    const op50 = try cache.storeMapping(50);
    try std.testing.expectEqual(@as(?u32, 10), op50.evicted_target_page);
    try std.testing.expectEqual(op10.draft_page_id, op50.draft_page_id);
    try std.testing.expectEqual(@as(?u32, null), cache.lookupDraftPage(10));
    try std.testing.expectEqual(@as(?u32, op50.draft_page_id), cache.lookupDraftPage(50));

    cache.unpin(op30.draft_page_id);
    cache.unpin(op40.draft_page_id);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u64, 2), cache.stats().evictions);
    cache.verifyInvariants();
}

test "invalidateTargetPage frees unpinned pages immediately and defers pinned pages safely" {
    const allocator = std.testing.allocator;
    var cache = try RadixDraftCache.init(allocator, 4);
    defer cache.deinit();

    const op_a = try cache.storeMapping(101);
    const op_b = try cache.storeMappingAndPin(102);

    // Invalidating non-existent target page is a safe no-op
    cache.invalidateTargetPage(999);
    try std.testing.expectEqual(@as(u64, 0), cache.stats().invalidations);

    // Invalidating unpinned target 101 frees its draft page immediately
    cache.invalidateTargetPage(101);
    try std.testing.expectEqual(@as(?u32, null), cache.lookupDraftPage(101));
    try std.testing.expectEqual(@as(u32, 3), cache.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().cached_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().detached_pages);
    cache.verifyInvariants();

    // Invalidating pinned target 102 immediately removes it from lookups (100% coherent!)
    // and defers physical page reclamation until unpin.
    cache.invalidateTargetPage(102);
    try std.testing.expectEqual(@as(?u32, null), cache.lookupDraftPage(102));
    try std.testing.expectEqual(@as(u32, 0), cache.stats().cached_pages);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().detached_pages);
    try std.testing.expectEqual(@as(u32, 1), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 3), cache.stats().free_pages);
    cache.verifyInvariants();

    // Target 102 can be re-stored cleanly onto a fresh free page while old draft slot is still detached
    const op_b_new = try cache.storeMapping(102);
    try std.testing.expect(!op_b_new.already_present);
    try std.testing.expect(op_b_new.draft_page_id != op_b.draft_page_id);
    cache.verifyInvariants();

    // Unpinning the old detached draft page returns it immediately to free_list
    cache.unpin(op_b.draft_page_id);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().detached_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 3), cache.stats().free_pages);
    _ = op_a;
    cache.verifyInvariants();

    // Reset clears everything cleanly
    cache.reset();
    try std.testing.expectEqual(@as(u32, 4), cache.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().cached_pages);
    try std.testing.expectEqual(@as(u64, 0), cache.stats().stores);
    cache.verifyInvariants();
}

test "edge cases and randomized stress test with verifyInvariants" {
    const allocator = std.testing.allocator;

    // Zero-capacity cache
    {
        var zero_cache = try RadixDraftCache.init(allocator, 0);
        defer zero_cache.deinit();
        try std.testing.expectError(error.OutOfPages, zero_cache.storeMapping(1));
        var out: [4]u32 = undefined;
        const plan = zero_cache.lookupRestorePlan(&.{1}, DRAFT_PAGE_TOKENS, DEFAULT_DRAFT_SWA_WINDOW, &out);
        try std.testing.expect(!plan.ok);
        zero_cache.verifyInvariants();
    }

    // Randomized stress test across store, restore, pin/unpin, eviction, and target invalidation
    var cache = try RadixDraftCache.init(allocator, 16);
    defer cache.deinit();

    var prng = std.Random.DefaultPrng.init(0xD4AF_7CA0_5EED_1234);
    const rng = prng.random();

    var pinned_buf: [64]u32 = undefined;
    var pinned_len: usize = 0;

    for (0..500) |_| {
        const op = rng.uintLessThan(u8, 10);
        if (op < 4) {
            const tpid = rng.uintLessThan(u32, 40);
            if (cache.storeMapping(tpid)) |res| {
                if (pinned_len < pinned_buf.len and rng.uintLessThan(u8, 5) == 0) {
                    cache.pin(res.draft_page_id);
                    pinned_buf[pinned_len] = res.draft_page_id;
                    pinned_len += 1;
                }
            } else |err| {
                try std.testing.expectEqual(error.OutOfPages, err);
            }
        } else if (op < 6) {
            const len: usize = 1 + rng.uintLessThan(usize, 12);
            var targets: [12]u32 = undefined;
            const base = rng.uintLessThan(u32, 28);
            for (0..len) |i| targets[i] = base + @as(u32, @intCast(i));
            var out: [12]u32 = undefined;
            // Use a 256-token (4-block) SWA window to exercise both < window and > window paths
            const plan = cache.lookupRestorePlan(targets[0..len], len * DRAFT_PAGE_TOKENS, 4 * DRAFT_PAGE_TOKENS, &out);
            if (plan.ok) {
                try std.testing.expectEqual(plan.num_blocks, plan.draft_pages.len);
                try std.testing.expectEqual(plan.end_tok - plan.start_tok, plan.num_blocks * DRAFT_PAGE_TOKENS);
                cache.unpinPages(plan.draft_pages);
            }
        } else if (op < 8) {
            const tpid = rng.uintLessThan(u32, 40);
            cache.invalidateTargetPage(tpid);
        } else if (pinned_len > 0) {
            pinned_len -= 1;
            cache.unpin(pinned_buf[pinned_len]);
        }
        cache.verifyInvariants();
    }

    while (pinned_len > 0) {
        pinned_len -= 1;
        cache.unpin(pinned_buf[pinned_len]);
    }
    try std.testing.expectEqual(@as(u32, 0), cache.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 0), cache.stats().detached_pages);
    cache.verifyInvariants();
}
