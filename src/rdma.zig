const std = @import("std");

pub const RdmaContext = opaque {};

extern "c" fn rdma_init_rails(
    rank_id: i32,
    world_size: i32,
    bind_or_peer_ip: [*:0]const u8,
    port: u16,
    dev0: [*:0]const u8,
    dev1: ?[*:0]const u8,
    dev2: ?[*:0]const u8,
    dev3: ?[*:0]const u8,
) ?*RdmaContext;
extern "c" fn rdma_destroy(ctx: *RdmaContext) void;
extern "c" fn rdma_rank(ctx: *const RdmaContext) i32;
extern "c" fn rdma_num_rails(ctx: *const RdmaContext) i32;
extern "c" fn rdma_send_buf(ctx: *RdmaContext) ?*anyopaque;
extern "c" fn rdma_recv_buf(ctx: *RdmaContext) ?*anyopaque;
extern "c" fn rdma_send_buf_slot(ctx: *RdmaContext, slot: i32) ?*anyopaque;
extern "c" fn rdma_recv_buf_slot(ctx: *RdmaContext, slot: i32) ?*anyopaque;
extern "c" fn rdma_slot_bytes(ctx: *const RdmaContext) usize;
extern "c" fn rdma_stream_max_bytes(ctx: *const RdmaContext) usize;
extern "c" fn rdma_stream_begin_dual(ctx: *RdmaContext, nbytes0: usize, nbytes1: usize) i32;
extern "c" fn rdma_stream_repost_recv(ctx: *RdmaContext, slot: i32) i32;
extern "c" fn rdma_stream_allreduce_sum_bf16(ctx: *RdmaContext, slot: i32, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) i32;
extern "c" fn rdma_barrier(ctx: *RdmaContext) i32;
extern "c" fn rdma_exchange(ctx: *RdmaContext, send_ptr: *const anyopaque, recv_ptr: *anyopaque, nbytes: usize) i32;
extern "c" fn rdma_allreduce_sum_bf16(ctx: *RdmaContext, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) i32;
extern "c" fn rdma_allreduce_sum_f32(ctx: *RdmaContext, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) i32;
extern "c" fn rdma_allgather(ctx: *RdmaContext, in_ptr: *const anyopaque, out_ptr: *anyopaque, bytes_per_rank: usize) i32;
extern "c" fn rdma_allgather_interleave_bf16(ctx: *RdmaContext, in_ptr: [*]const u16, out_ptr: [*]u16, num_rows: usize, half_cols: usize) i32;
extern "c" fn rdma_broadcast(ctx: *RdmaContext, buf_ptr: *anyopaque, nbytes: usize, root_rank: i32) i32;
extern "c" fn rdma_ctrl_broadcast(ctx: *RdmaContext, buf_ptr: *anyopaque, nbytes: usize) i32;

pub const Rdma = struct {
    ptr: *RdmaContext,

    pub fn init(rank_id: i32, world_size: i32, ip: [:0]const u8, port: u16, dev0: [:0]const u8, dev1: ?[:0]const u8) !Rdma {
        return initRails(rank_id, world_size, ip, port, dev0, dev1, null, null);
    }

    pub fn initRails(
        rank_id: i32,
        world_size: i32,
        ip: [:0]const u8,
        port: u16,
        dev0: [:0]const u8,
        dev1: ?[:0]const u8,
        dev2: ?[:0]const u8,
        dev3: ?[:0]const u8,
    ) !Rdma {
        const d1_ptr: ?[*:0]const u8 = if (dev1) |d| d.ptr else null;
        const d2_ptr: ?[*:0]const u8 = if (dev2) |d| d.ptr else null;
        const d3_ptr: ?[*:0]const u8 = if (dev3) |d| d.ptr else null;
        const p = rdma_init_rails(rank_id, world_size, ip.ptr, port, dev0.ptr, d1_ptr, d2_ptr, d3_ptr) orelse return error.RdmaInitFailed;
        return .{ .ptr = p };
    }

    pub fn deinit(self: *Rdma) void {
        rdma_destroy(self.ptr);
    }

    pub fn getRank(self: *const Rdma) i32 {
        return rdma_rank(self.ptr);
    }

    pub fn numRails(self: *const Rdma) i32 {
        return rdma_num_rails(self.ptr);
    }

    pub fn sendBufPtr(self: *Rdma) *anyopaque {
        return rdma_send_buf(self.ptr).?;
    }

    pub fn recvBufPtr(self: *Rdma) *anyopaque {
        return rdma_recv_buf(self.ptr).?;
    }

    pub fn sendBufSlotPtr(self: *Rdma, slot: i32) *anyopaque {
        return rdma_send_buf_slot(self.ptr, slot).?;
    }

    pub fn recvBufSlotPtr(self: *Rdma, slot: i32) *anyopaque {
        return rdma_recv_buf_slot(self.ptr, slot).?;
    }

    pub fn slotBytes(self: *const Rdma) usize {
        return rdma_slot_bytes(self.ptr);
    }

    pub fn streamMaxBytes(self: *const Rdma) usize {
        return rdma_stream_max_bytes(self.ptr);
    }

    pub fn streamBeginDual(self: *Rdma, nbytes0: usize, nbytes1: usize) !void {
        if (rdma_stream_begin_dual(self.ptr, nbytes0, nbytes1) != 0) return error.RdmaStreamBeginFailed;
    }

    pub fn streamRepostRecv(self: *Rdma, slot: i32) !void {
        if (rdma_stream_repost_recv(self.ptr, slot) != 0) return error.RdmaStreamRepostFailed;
    }

    pub fn streamAllReduceSumBf16(self: *Rdma, slot: i32, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) !void {
        if (rdma_stream_allreduce_sum_bf16(self.ptr, slot, in_ptr, out_ptr, count) != 0) return error.RdmaStreamAllReduceFailed;
    }

    pub fn barrier(self: *Rdma) !void {
        if (rdma_barrier(self.ptr) != 0) return error.RdmaBarrierFailed;
    }

    pub fn exchange(self: *Rdma, send_ptr: *const anyopaque, recv_ptr: *anyopaque, nbytes: usize) !void {
        if (rdma_exchange(self.ptr, send_ptr, recv_ptr, nbytes) != 0) return error.RdmaExchangeFailed;
    }

    pub fn allReduceSumBf16(self: *Rdma, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) !void {
        if (rdma_allreduce_sum_bf16(self.ptr, in_ptr, out_ptr, count) != 0) return error.RdmaAllReduceFailed;
    }

    pub fn allReduceSumF32(self: *Rdma, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) !void {
        if (rdma_allreduce_sum_f32(self.ptr, in_ptr, out_ptr, count) != 0) return error.RdmaAllReduceFailed;
    }

    pub fn allGather(self: *Rdma, in_ptr: *const anyopaque, out_ptr: *anyopaque, bytes_per_rank: usize) !void {
        if (rdma_allgather(self.ptr, in_ptr, out_ptr, bytes_per_rank) != 0) return error.RdmaAllGatherFailed;
    }

    pub fn allGatherInterleaveBf16(self: *Rdma, in_ptr: [*]const u16, out_ptr: [*]u16, num_rows: usize, half_cols: usize) !void {
        if (rdma_allgather_interleave_bf16(self.ptr, in_ptr, out_ptr, num_rows, half_cols) != 0) return error.RdmaAllGatherFailed;
    }

    pub fn broadcast(self: *Rdma, buf_ptr: *anyopaque, nbytes: usize, root_rank: i32) !void {
        if (rdma_broadcast(self.ptr, buf_ptr, nbytes, root_rank) != 0) return error.RdmaBroadcastFailed;
    }

    pub fn ctrlBroadcast(self: *Rdma, buf_ptr: *anyopaque, nbytes: usize) !void {
        if (rdma_ctrl_broadcast(self.ptr, buf_ptr, nbytes) != 0) return error.RdmaCtrlFailed;
    }
};
