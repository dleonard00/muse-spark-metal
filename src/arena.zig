const std = @import("std");
const metal = @import("metal.zig");
const tiger = @import("tiger.zig");

/// Default per-slab cap: 16 GiB (clean, fine-grained IOGPU residency slabs that avoid
/// massive contiguous 240 GiB GPU VA wiring stalls or kernel unmap pressure on macOS).
pub const DEFAULT_SLAB_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Default GPU buffer alignment (256 bytes, optimal for Metal 4 argument table addresses).
pub const DEFAULT_ALIGN: usize = 256;

/// Apple Silicon unified-memory VM page size (16 KiB).
pub const PAGE_ALIGN: usize = 16 * 1024;

/// Fixed upper bound on slabs per arena (32 * 16 GiB = 512 GiB) so GpuArena
/// never allocates heap memory internally.
pub const MAX_SLABS: usize = 32;

/// Contiguous view into a shared Metal slab with both CPU pointer and GPU address.
pub const GpuSlice = struct {
    host_ptr: [*]u8,
    gpu_addr: u64,
    size: usize,

    pub const empty: GpuSlice = .{
        .host_ptr = @ptrFromInt(DEFAULT_ALIGN),
        .gpu_addr = 0,
        .size = 0,
    };

    pub inline fn isEmpty(self: GpuSlice) bool {
        return self.size == 0;
    }

    pub inline fn asBytes(self: GpuSlice) []u8 {
        if (self.size == 0) return &.{};
        return self.host_ptr[0..self.size];
    }

    pub inline fn asConstBytes(self: GpuSlice) []const u8 {
        if (self.size == 0) return &.{};
        return self.host_ptr[0..self.size];
    }

    pub inline fn asSlice(self: GpuSlice, comptime T: type) []T {
        if (self.size == 0) return &.{};
        tiger.assertAlways(self.size % @sizeOf(T) == 0, "GpuSlice.asSlice size must be multiple of element size");
        tiger.assertAlways(@intFromPtr(self.host_ptr) % @alignOf(T) == 0, "GpuSlice.asSlice host_ptr misaligned");
        const typed: [*]T = @ptrCast(@alignCast(self.host_ptr));
        return typed[0 .. self.size / @sizeOf(T)];
    }

    pub inline fn asConstSlice(self: GpuSlice, comptime T: type) []const T {
        if (self.size == 0) return &.{};
        tiger.assertAlways(self.size % @sizeOf(T) == 0, "GpuSlice.asConstSlice size must be multiple of element size");
        tiger.assertAlways(@intFromPtr(self.host_ptr) % @alignOf(T) == 0, "GpuSlice.asConstSlice host_ptr misaligned");
        const typed: [*]const T = @ptrCast(@alignCast(self.host_ptr));
        return typed[0 .. self.size / @sizeOf(T)];
    }

    /// Returns a zero-copy sub-range of this slice (e.g. for dynamic row-parallel slicing or per-expert indexing).
    pub inline fn subslice(self: GpuSlice, byte_offset: usize, byte_len: usize) GpuSlice {
        tiger.assertAlways(byte_offset <= self.size and byte_len <= self.size - byte_offset, "GpuSlice.subslice out of bounds");
        if (byte_len == 0) return GpuSlice.empty;
        return .{
            .host_ptr = self.host_ptr + byte_offset,
            .gpu_addr = self.gpu_addr + @as(u64, byte_offset),
            .size = byte_len,
        };
    }
};

/// Pure-CPU dry-run planner that simulates GpuArena slab splitting and alignment
/// identically so exact Metal slabs can be pre-allocated up front with zero post-init allocations.
pub const BudgetPlan = struct {
    slab_used: [MAX_SLABS]usize = @splat(0),
    num_slabs: usize = 0,
    max_slab_bytes: usize = DEFAULT_SLAB_BYTES,
    payload_bytes: usize = 0,
    alloc_count: usize = 0,

    pub fn init(max_slab_bytes: usize) BudgetPlan {
        const cap = if (max_slab_bytes == 0) DEFAULT_SLAB_BYTES else max_slab_bytes;
        tiger.assertAlways(cap >= PAGE_ALIGN, "max_slab_bytes must be >= 16 KiB");
        tiger.assertAlways((cap & (PAGE_ALIGN - 1)) == 0, "max_slab_bytes must be 16 KiB page-aligned");
        return .{ .max_slab_bytes = cap };
    }

    pub fn reserve(self: *BudgetPlan, bytes: usize, alignment: usize) void {
        if (bytes == 0) return;
        const al = if (alignment == 0) DEFAULT_ALIGN else alignment;
        tiger.assertAlways(al != 0 and (al & (al - 1)) == 0, "BudgetPlan alignment must be power of 2");
        tiger.assertAlways(al <= PAGE_ALIGN, "BudgetPlan alignment must be <= 16 KiB");
        tiger.assertAlways(bytes <= self.max_slab_bytes, "Single allocation exceeds max_slab_bytes");

        if (self.num_slabs == 0) {
            self.num_slabs = 1;
            self.slab_used[0] = 0;
        }

        var cur = self.num_slabs - 1;
        var off = tiger.alignUp(self.slab_used[cur], al);
        if (off + bytes > self.max_slab_bytes) {
            tiger.assertAlways(self.num_slabs < MAX_SLABS, "BudgetPlan exceeded MAX_SLABS");
            cur = self.num_slabs;
            self.num_slabs += 1;
            self.slab_used[cur] = 0;
            off = 0;
        }

        self.slab_used[cur] = off + bytes;
        self.payload_bytes += bytes;
        self.alloc_count += 1;
    }

    pub fn reserveDefault(self: *BudgetPlan, bytes: usize) void {
        self.reserve(bytes, DEFAULT_ALIGN);
    }

    /// Page-rounded Metal buffer capacity for slab `idx`.
    pub fn slabCapacity(self: *const BudgetPlan, idx: usize) usize {
        tiger.assertAlways(idx < self.num_slabs, "BudgetPlan.slabCapacity index out of bounds");
        const raw = self.slab_used[idx];
        if (raw == 0) return PAGE_ALIGN;
        const rounded = tiger.alignUp(raw, PAGE_ALIGN);
        return @min(rounded, self.max_slab_bytes);
    }

    /// Total unified-memory bytes across all Metal slabs.
    pub fn totalSlabBytes(self: *const BudgetPlan) usize {
        var total: usize = 0;
        for (0..self.num_slabs) |i| {
            total += self.slabCapacity(i);
        }
        return total;
    }
};

pub const Slab = struct {
    buf: metal.Buffer,
    base_host: [*]u8,
    base_gpu: u64,
    capacity: usize,
    used: usize,
};

/// Unified-memory Metal bump arena managing 1..N `storageModeShared` slabs
/// (each capped at `max_slab_bytes`, default 240 GiB).
///
/// All Metal buffer allocations occur exclusively during `init*`; `alloc()` performs
/// zero OS/Metal/heap allocations.
pub const GpuArena = struct {
    slabs: [MAX_SLABS]Slab = undefined,
    num_slabs: usize = 0,
    cur_slab: usize = 0,
    max_slab_bytes: usize = DEFAULT_SLAB_BYTES,
    total_capacity: usize = 0,
    total_used: usize = 0,
    alloc_count: usize = 0,
    committed: bool = false,

    /// Pre-allocates exact Metal slabs matching a dry-run `BudgetPlan`.
    pub fn initFromPlan(ctx: *metal.Context, plan: *const BudgetPlan) !GpuArena {
        var arena = GpuArena{
            .max_slab_bytes = plan.max_slab_bytes,
        };
        errdefer arena.deinit(ctx);

        for (0..plan.num_slabs) |i| {
            const cap = plan.slabCapacity(i);
            tiger.assertAlways(cap > 0 and cap <= plan.max_slab_bytes, "Invalid planned slab capacity");
            const buf = try ctx.allocBuf(cap);
            const host = buf.contents();
            const gpu = buf.gpuAddr();
            tiger.assertAlways((@intFromPtr(host) & (DEFAULT_ALIGN - 1)) == 0, "Metal slab host_ptr not 256B aligned");
            tiger.assertAlways((gpu & (DEFAULT_ALIGN - 1)) == 0, "Metal slab gpu_addr not 256B aligned");

            arena.slabs[arena.num_slabs] = .{
                .buf = buf,
                .base_host = host,
                .base_gpu = gpu,
                .capacity = cap,
                .used = 0,
            };
            arena.num_slabs += 1;
            arena.total_capacity += cap;
            // Incremental slab-by-slab residency wiring: smoothly evicts clean file cache (+16 GiB/step)
            // instead of hitting macOS IOGPU's monolithic 256 GiB reclaim cliff on the first GPU submit.
            try ctx.commitResidency();
            arena.committed = true;
        }
        return arena;
    }

    /// Pre-allocates 1..N slabs covering `total_bytes`, each capped at `max_slab_bytes`
    /// (pass 0 for `DEFAULT_SLAB_BYTES` = 240 GiB).
    pub fn init(ctx: *metal.Context, total_bytes: usize, max_slab_bytes: usize) !GpuArena {
        const cap = if (max_slab_bytes == 0) DEFAULT_SLAB_BYTES else max_slab_bytes;
        tiger.assertAlways(cap >= PAGE_ALIGN and (cap & (PAGE_ALIGN - 1)) == 0, "max_slab_bytes must be 16 KiB aligned");

        var plan = BudgetPlan.init(cap);
        var rem = total_bytes;
        while (rem > 0) {
            const chunk = @min(rem, cap);
            tiger.assertAlways(plan.num_slabs < MAX_SLABS, "GpuArena.init exceeded MAX_SLABS");
            plan.slab_used[plan.num_slabs] = chunk;
            plan.num_slabs += 1;
            rem -= chunk;
        }
        return initFromPlan(ctx, &plan);
    }

    pub fn deinit(self: *GpuArena, ctx: *metal.Context) void {
        for (0..self.num_slabs) |i| {
            ctx.freeBuf(self.slabs[i].buf);
        }
        self.num_slabs = 0;
        self.cur_slab = 0;
        self.total_capacity = 0;
        self.total_used = 0;
        self.alloc_count = 0;
        self.committed = false;
    }

    /// Bump-allocates `bytes` aligned to `alignment` (0 -> `DEFAULT_ALIGN` = 256 bytes).
    /// Zero post-init allocations: panics via TigerStyle assertion if slabs are exhausted.
    pub fn alloc(self: *GpuArena, bytes: usize, alignment: usize) GpuSlice {
        if (bytes == 0) return GpuSlice.empty;

        const al = if (alignment == 0) DEFAULT_ALIGN else alignment;
        tiger.assertAlways(al != 0 and (al & (al - 1)) == 0, "GpuArena.alloc alignment must be power of 2");
        tiger.assertAlways(al <= PAGE_ALIGN, "GpuArena.alloc alignment must be <= 16 KiB");
        tiger.assertAlways(self.num_slabs > 0, "GpuArena.alloc called on empty arena");

        while (true) {
            tiger.assertAlways(self.cur_slab < self.num_slabs, "GpuArena exhausted all pre-allocated slabs");
            const slab = &self.slabs[self.cur_slab];
            const off = tiger.alignUp(slab.used, al);
            if (off + bytes <= slab.capacity) {
                const host = slab.base_host + off;
                const gpu = slab.base_gpu + @as(u64, off);
                tiger.assertAlways((@intFromPtr(host) & (al - 1)) == 0, "GpuArena host_ptr alignment violated");
                tiger.assertAlways((gpu & (al - 1)) == 0, "GpuArena gpu_addr alignment violated");

                slab.used = off + bytes;
                self.total_used += bytes;
                self.alloc_count += 1;
                return .{
                    .host_ptr = host,
                    .gpu_addr = gpu,
                    .size = bytes,
                };
            }
            self.cur_slab += 1;
        }
    }

    /// Convenience wrapper using `DEFAULT_ALIGN` (256 bytes).
    pub fn allocDefault(self: *GpuArena, bytes: usize) GpuSlice {
        return self.alloc(bytes, DEFAULT_ALIGN);
    }

    /// Commits all arena slabs into the Metal 4 residency set.
    pub fn commit(self: *GpuArena, ctx: *metal.Context) !void {
        try ctx.commitResidency();
        self.committed = true;
    }

    /// Resets bump cursors to 0 without freeing slabs (useful for scratch/activation arenas).
    pub fn reset(self: *GpuArena) void {
        for (0..self.num_slabs) |i| {
            self.slabs[i].used = 0;
        }
        self.cur_slab = 0;
        self.total_used = 0;
        self.alloc_count = 0;
    }
};

test "BudgetPlan multi-slab splitting and alignment" {
    const cap: usize = 64 * 1024; // 64 KiB test slab cap
    var plan = BudgetPlan.init(cap);

    plan.reserve(300, 256);
    try std.testing.expectEqual(@as(usize, 1), plan.num_slabs);
    try std.testing.expectEqual(@as(usize, 300), plan.slab_used[0]);

    plan.reserve(100, 256);
    try std.testing.expectEqual(@as(usize, 512 + 100), plan.slab_used[0]);

    // Allocation that overflows slab 0 must advance to slab 1
    plan.reserve(64 * 1024, 256);
    try std.testing.expectEqual(@as(usize, 2), plan.num_slabs);
    try std.testing.expectEqual(@as(usize, 64 * 1024), plan.slab_used[1]);
    try std.testing.expectEqual(@as(usize, 16 * 1024), plan.slabCapacity(0));
    try std.testing.expectEqual(@as(usize, 64 * 1024), plan.slabCapacity(1));
    try std.testing.expectEqual(@as(usize, 80 * 1024), plan.totalSlabBytes());
    try std.testing.expectEqual(@as(usize, 300 + 100 + 64 * 1024), plan.payload_bytes);
}

test "GpuSlice subslice and typed views" {
    var backing: [512]u8 align(256) = @splat(0);
    const s = GpuSlice{
        .host_ptr = &backing,
        .gpu_addr = 0x1000_0000,
        .size = 512,
    };
    const f32s = s.asSlice(f32);
    try std.testing.expectEqual(@as(usize, 128), f32s.len);
    f32s[64] = 3.25;

    const sub = s.subslice(256, 256);
    try std.testing.expectEqual(@as(u64, 0x1000_0100), sub.gpu_addr);
    try std.testing.expectEqual(@as(f32, 3.25), sub.asConstSlice(f32)[0]);
    try std.testing.expect(GpuSlice.empty.isEmpty());
    try std.testing.expectEqual(@as(usize, 0), GpuSlice.empty.asBytes().len);
}
