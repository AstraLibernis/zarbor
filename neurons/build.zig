// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

const std = @import("std");

/// Compute shaders in shaders/<name>.comp; each is importable as "<name>.spv".
const shaders = [_][]const u8{ "axpy", "nn_forward", "nn_loss", "nn_grad_w", "nn_delta", "nn_adam" };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // zstrata supplies the thread pool and the Vulkan layer, as for zstrata-bench.
    const zstrata_dep = b.dependency("zstrata", .{ .target = target, .optimize = optimize, .@"lib-only" = true });
    const vulkan = b.dependency("vulkan", .{
        .registry = b.dependency("vulkan_headers", .{}).path("registry/vk.xml"),
    }).module("vulkan-zig");
    const gpu = b.createModule(.{
        .root_source_file = zstrata_dep.path("src/gpu.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "vulkan", .module = vulkan }},
    });

    // The pool straight from its file: zstrata's library module would put
    // lib/simd.zig in a second module next to gpu.zig's own import of it.
    const pool = b.createModule(.{
        .root_source_file = zstrata_dep.path("src/cpu/pool.zig"),
        .target = target,
        .optimize = optimize,
    });

    // The library other projects import as "zneuro".
    const mod = b.addModule("zneuro", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "pool", .module = pool },
            .{ .name = "gpu", .module = gpu },
        },
    });
    for (shaders) |name| {
        mod.addAnonymousImport(b.fmt("{s}.spv", .{name}), .{ .root_source_file = compileShader(b, name) });
    }

    const exe = b.addExecutable(.{ .name = "zneuro", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.installArtifact(exe);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step("run", "Run zneuro").dependOn(&run.step);

    // Experiments: measurements recorded in docs/PLAN.md.
    const l4 = b.addExecutable(.{ .name = "l4", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/l4.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    const run_l4 = b.addRunArtifact(l4);
    run_l4.addPassthruArgs();
    b.step("l4", "L4 experiment: does each training ability help?").dependOn(&run_l4.step);
    const shapes = b.addExecutable(.{ .name = "shapes", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/shapes.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    const run_shapes = b.addRunArtifact(shapes);
    run_shapes.addPassthruArgs();
    b.step("shapes", "Harder pictures: spirals with more arms, mazes, a galaxy").dependOn(&run_shapes.step);
    const goebel = b.addExecutable(.{ .name = "goebel", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/goebel.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    const run_goebel = b.addRunArtifact(goebel);
    run_goebel.addPassthruArgs();
    b.step("goebel", "Build the Göbel strip packing from scored parts").dependOn(&run_goebel.step);

    // GPU tests open the real card and skip when there is none. In Debug the
    // validation layer is used when it can be found.
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    useLocalLayers(b, tests);
    b.step("test", "Run unit tests").dependOn(&tests.step);

    const check = b.addTest(.{ .root_module = mod });
    b.step("check", "Type-check without running").dependOn(&check.step);
}

/// shaders/<name>.comp -> SPIR-V with glslc from `$VKPREFIX/bin` (default: the per-user shaderc
/// at `%USERPROFILE%\.local\shaderc` on Windows, `~/.local/vulkan/usr` elsewhere).
fn compileShader(b: *std.Build, name: []const u8) std.Build.LazyPath {
    const env = &b.graph.environ_map;
    const windows = b.graph.host.result.os.tag == .windows;
    const prefix = env.get("VKPREFIX") orelse if (windows)
        b.fmt("{s}/.local/shaderc", .{env.get("USERPROFILE") orelse @panic("set VKPREFIX to find glslc")})
    else
        b.fmt("{s}/.local/vulkan/usr", .{env.get("HOME") orelse @panic("set VKPREFIX to find glslc")});
    const glslc = b.addSystemCommand(&.{ b.fmt("{s}/bin/{s}", .{ prefix, if (windows) "glslc.exe" else "glslc" }), "--target-env=vulkan1.3", "-O", "-o" });
    const spv = glslc.addOutputFileArg(b.fmt("{s}.spv", .{name}));
    glslc.addFileArg(b.path(b.fmt("shaders/{s}.comp", .{name})));
    // The shared include: without this, editing it left stale shaders in
    // the cache (found when new activations failed only on the card).
    glslc.addFileInput(b.path("shaders/nn_common.glsl"));
    return spv;
}

/// Lets the tests find the validation layer in the per-user folder (`$VKLAYERS` overrides).
fn useLocalLayers(b: *std.Build, run: *std.Build.Step.Run) void {
    const env = &b.graph.environ_map;
    if (env.get("VKLAYERS")) |layers| {
        run.setEnvironmentVariable("VK_ADD_LAYER_PATH", layers);
    } else if (b.graph.host.result.os.tag == .windows) {
        if (env.get("USERPROFILE")) |home| run.setEnvironmentVariable("VK_ADD_LAYER_PATH", b.fmt("{s}/.local/vk-layers", .{home}));
    }
}
