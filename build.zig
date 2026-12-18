const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    // Default to ReleaseFast (TigerStyle assertions remain active via assertAlways).
    const optimize: std.builtin.Optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: fast (default), safe, small, debug",
    ) orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };

    const sdk_path = b.option(
        []const u8,
        "sdk-path",
        "macOS SDK path",
    ) orelse "/Applications/Xcode-27.2.0.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk";

    // 1. Compile all Metal 4.1 shaders (.metal -> .air -> muse_spark.metallib)
    const metal_sources = [_]struct {
        src: []const u8,
        air: []const u8,
        fast_math: bool = true,
        define: ?[]const u8 = null,
    }{
        .{ .src = "metal/bench_hw.metal", .air = "bench_hw.air" },
        .{ .src = "metal/kernels_gemv.metal", .air = "kernels_gemv.air" },
        .{ .src = "metal/kernels_muse.metal", .air = "kernels_muse.air" },
        .{ .src = "metal/kernels_muse.metal", .air = "kernels_muse_precise.air", .fast_math = false, .define = "-DMUSE_PRECISE_MATH" },
        .{ .src = "metal/kernels_prefill.metal", .air = "kernels_prefill.air" },
        .{ .src = "metal/kernels_draft.metal", .air = "kernels_draft.air" },
        .{ .src = "metal/kernels_vision.metal", .air = "kernels_vision.air" },
        .{ .src = "metal/kernels_audio.metal", .air = "kernels_audio.air" },
    };

    var air_files: [metal_sources.len]std.Build.LazyPath = undefined;
    for (metal_sources, 0..) |ms, idx| {
        const mc = b.addSystemCommand(&.{
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal4.1",
            "-O3",
            if (ms.fast_math) "-ffast-math" else "-fno-fast-math",
        });
        if (ms.define) |def| {
            mc.addArg(def);
        }
        mc.addArg("-I");
        mc.addDirectoryArg(b.path("metal"));
        mc.addArg("-c");
        mc.addFileArg(b.path(ms.src));
        mc.addFileInput(b.path("metal/common.metal"));
        mc.addArg("-o");
        air_files[idx] = mc.addOutputFileArg(ms.air);
    }

    const mlib_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "metallib",
    });
    for (air_files) |air| {
        mlib_cmd.addFileArg(air);
    }
    mlib_cmd.addArg("-o");
    const metallib_file = mlib_cmd.addOutputFileArg("muse_spark.metallib");
    const install_mlib = b.addInstallBinFile(metallib_file, "muse_spark.metallib");
    b.getInstallStep().dependOn(&install_mlib.step);

    // 2. Compile Objective-C++ Metal 4 bridge, C RDMA transport, and Obj-C macOS media decoder
    const metal_bridge_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang++",
        "-O3",
        "-std=c++20",
        "-fobjc-arc",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    metal_bridge_cmd.addDirectoryArg(b.path("native"));
    metal_bridge_cmd.addArg("-c");
    metal_bridge_cmd.addFileArg(b.path("native/metal_bridge.mm"));
    metal_bridge_cmd.addFileInput(b.path("native/metal_bridge.h"));
    metal_bridge_cmd.addArg("-o");
    const metal_bridge_obj = metal_bridge_cmd.addOutputFileArg("metal_bridge.o");

    const rdma_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang",
        "-O3",
        "-std=c11",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    rdma_cmd.addDirectoryArg(b.path("native"));
    rdma_cmd.addArg("-c");
    rdma_cmd.addFileArg(b.path("native/rdma_transport.c"));
    rdma_cmd.addFileInput(b.path("native/rdma_transport.h"));
    rdma_cmd.addArg("-o");
    const rdma_obj = rdma_cmd.addOutputFileArg("rdma_transport.o");

    const media_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang",
        "-O3",
        "-fobjc-arc",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    media_cmd.addDirectoryArg(b.path("native"));
    media_cmd.addArg("-c");
    media_cmd.addFileArg(b.path("native/media_macos.m"));
    media_cmd.addFileInput(b.path("native/media_macos.h"));
    media_cmd.addArg("-o");
    const media_obj = media_cmd.addOutputFileArg("media_macos.o");

    // Helper to configure native links for both exe and test modules
    const linkNative = struct {
        fn apply(
            b_ref: *std.Build,
            mod: *std.Build.Module,
            sdk: []const u8,
            mb_obj: std.Build.LazyPath,
            r_obj: std.Build.LazyPath,
            m_obj: std.Build.LazyPath,
        ) void {
            mod.addIncludePath(b_ref.path("native"));
            mod.addSystemIncludePath(.{ .cwd_relative = b_ref.fmt("{s}/usr/include", .{sdk}) });
            mod.addSystemFrameworkPath(.{ .cwd_relative = b_ref.fmt("{s}/System/Library/Frameworks", .{sdk}) });
            mod.addLibraryPath(.{ .cwd_relative = b_ref.fmt("{s}/usr/lib", .{sdk}) });

            mod.addObjectFile(mb_obj);
            mod.addObjectFile(r_obj);
            mod.addObjectFile(m_obj);

            mod.linkFramework("Metal", .{});
            mod.linkFramework("Foundation", .{});
            mod.linkFramework("ImageIO", .{});
            mod.linkFramework("CoreGraphics", .{});
            mod.linkFramework("Accelerate", .{});
            mod.linkFramework("AVFoundation", .{});
            mod.linkFramework("AudioToolbox", .{});
            mod.linkFramework("CoreMedia", .{});
            mod.linkFramework("CoreVideo", .{});
            mod.linkSystemLibrary("c++", .{});
            mod.linkSystemLibrary("objc", .{});
        }
    }.apply;

    // 3. Zig root module
    const root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkNative(b, root_module, sdk_path, metal_bridge_obj, rdma_obj, media_obj);

    const exe = b.addExecutable(.{
        .name = "muse-spark-metal",
        .root_module = root_module,
    });
    b.installArtifact(exe);

    // 4. Unit tests (`zig build test`)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkNative(b, test_mod, sdk_path, metal_bridge_obj, rdma_obj, media_obj);

    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    run_tests.step.dependOn(&install_mlib.step);
    run_tests.has_side_effects = true;
    const test_step = b.step("test", "Run Zig unit tests");
    test_step.dependOn(&run_tests.step);
}
