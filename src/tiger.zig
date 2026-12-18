const std = @import("std");

/// Release-active TigerStyle invariant assertion (remains active in ReleaseFast).
pub inline fn assertAlways(ok: bool, comptime msg: []const u8) void {
    if (!ok) {
        std.debug.panic("TIGER INVARIANT FAILED: {s}", .{msg});
    }
}

pub inline fn assertEq(comptime T: type, a: T, b: T, comptime msg: []const u8) void {
    if (a != b) {
        std.debug.panic("TIGER INVARIANT FAILED ({s}): expected {}, got {}", .{ msg, b, a });
    }
}

pub inline fn alignUp(val: usize, alignment: usize) usize {
    assertAlways(alignment != 0 and (alignment & (alignment - 1)) == 0, "power-of-2 alignment");
    return (val + alignment - 1) & ~(alignment - 1);
}

test "alignUp" {
    try std.testing.expectEqual(@as(usize, 256), alignUp(1, 256));
    try std.testing.expectEqual(@as(usize, 256), alignUp(256, 256));
    try std.testing.expectEqual(@as(usize, 512), alignUp(257, 256));
}
