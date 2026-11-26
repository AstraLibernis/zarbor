// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

const std = @import("std");

/// Compute shaders in shaders/<name>.comp; each is importable as "<name>.spv".
const shaders = [_][]const u8{ "axpy", "nn_forward", "nn_loss", "nn_grad_w", "nn_delta", "nn_adam", "nn_conv_forward", "nn_conv_grad_w", "nn_conv_grad_sum", "nn_conv_delta", "nn_conv_forward_narrow", "nn_conv_delta_narrow" };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // zstrata supplies the thread pool and the Vulkan layer, as for zstrata-bench.
    const zstrata_dep = b.dependency("zstrata", .{ .target = target, .optimize = optimize, .@"lib-only" = true });
    const vulkan = b.dependency("vulkan", .{
        .registry = b.dependency("vulkan_headers", .{}).path("registry/vk.xml"),
    }).module("vulkan-zig");
    // The library other projects import as "zneuro".
    const mod = libModule(b, zstrata_dep, vulkan, target, optimize, true);

    const exe = b.addExecutable(.{ .name = "zneuro", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.installArtifact(exe);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    // A Debug build turns validation on: find the layer as the tests do.
    useLocalLayers(b, run);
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
    const matrix = b.addExecutable(.{ .name = "matrix", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/matrix.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("matrix", "What helps what: every challenge against every option").dependOn(&b.addRunArtifact(matrix).step);
    const blocks = b.addExecutable(.{ .name = "blocks", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/blocks.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("blocks", "Walls against blocks on the Game of Life").dependOn(&b.addRunArtifact(blocks).step);
    // Installed, not run: run zig-out/bin/patches directly so its output
    // streams (the build runner holds a step's output until it exits).
    const patches = b.addExecutable(.{ .name = "patches", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/patches.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("patches", "Build the patch-shape experiment (run zig-out/bin/patches [maps])").dependOn(&b.addInstallArtifact(patches, .{}).step);
    const blockspeed = b.addExecutable(.{ .name = "blockspeed", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/blockspeed.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("blockspeed", "Build the block timing tables (run zig-out/bin/blockspeed [fill])").dependOn(&b.addInstallArtifact(blockspeed, .{}).step);
    const blocksweep = b.addExecutable(.{ .name = "blocksweep", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/blocksweep.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("blocksweep", "Build the block size and batch sweeps (run zig-out/bin/blocksweep [size|batch] [plain|cpu])").dependOn(&b.addInstallArtifact(blocksweep, .{}).step);
    const allchallenges = b.addExecutable(.{ .name = "allchallenges", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/allchallenges.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("allchallenges", "Build: every challenge through the runner (run zig-out/bin/allchallenges [cpu])").dependOn(&b.addInstallArtifact(allchallenges, .{}).step);
    const shapeproof = b.addExecutable(.{ .name = "shapeproof", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/shapeproof.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("shapeproof", "Build: do patch shapes help? (run zig-out/bin/shapeproof [dry])").dependOn(&b.addInstallArtifact(shapeproof, .{}).step);
    const selfplay = b.addExecutable(.{ .name = "selfplay", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/selfplay.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("selfplay", "Build: self-play rounds on tic-tac-toe, graded by the oracle (run zig-out/bin/selfplay [window N] [games N] [explore F] [lambda F] [dry])").dependOn(&b.addInstallArtifact(selfplay, .{}).step);
    const placecost = b.addExecutable(.{ .name = "placecost", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/placecost.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("placecost", "Build: a learned cost model for placement (run zig-out/bin/placecost collect N | fit)").dependOn(&b.addInstallArtifact(placecost, .{}).step);
    const gradients = b.addExecutable(.{ .name = "gradients", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/gradients.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    b.step("gradients", "Build: each tool swept over a range against every challenge (run zig-out/bin/gradients [KNOB | combo [dry]])").dependOn(&b.addInstallArtifact(gradients, .{}).step);
    const goebel = b.addExecutable(.{ .name = "goebel", .root_module = b.createModule(.{
        .root_source_file = b.path("experiments/goebel.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zneuro", .module = mod }},
    }) });
    const run_goebel = b.addRunArtifact(goebel);
    run_goebel.addPassthruArgs();
    b.step("goebel", "Build the Göbel strip packing from scored parts").dependOn(&run_goebel.step);

    // Every experiment compiled and installed, none run: checks that an API
    // change left none of them broken.
    const all_experiments = b.step("experiments", "Build every experiment without running any (zig-out/bin)");
    for ([_]*std.Build.Step.Compile{ l4, shapes, matrix, blocks, patches, blockspeed, blocksweep, allchallenges, gradients, goebel, shapeproof, selfplay, placecost }) |e| {
        all_experiments.dependOn(&b.addInstallArtifact(e, .{}).step);
    }

    // GPU tests open the real card and skip when there is none. In Debug the
    // validation layer is used when it can be found.
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    useLocalLayers(b, tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&tests.step);
    // Experiments' own logic (gradients combo: the Pareto front).
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gradients.root_module })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shapeproof.root_module })).step);

    const check = b.addTest(.{ .root_module = mod });
    b.step("check", "Type-check without running").dependOn(&check.step);

    // The capability gate: what zneuro is measured to do (src/capability.zig).
    // Always ReleaseFast, whatever -Doptimize says: it trains real networks.
    const fast = libModule(b, zstrata_dep, vulkan, target, .ReleaseFast, false);
    const cap = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/capability.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "zneuro", .module = fast }},
    }) });
    const run_cap = b.addRunArtifact(cap);
    run_cap.has_side_effects = true;
    b.step("capability", "The capability gate: train real problems, check measured abilities (ReleaseFast)").dependOn(&run_cap.step);
}

/// The zneuro module (pool, Vulkan layer, compiled shaders) at one optimize
/// mode; `public` registers it as the package's "zneuro" module.
fn libModule(b: *std.Build, zstrata_dep: *std.Build.Dependency, vulkan: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, public: bool) *std.Build.Module {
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
    const opts: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "pool", .module = pool },
            .{ .name = "gpu", .module = gpu },
        },
    };
    const mod = if (public) b.addModule("zneuro", opts) else b.createModule(opts);
    for (shaders) |name| {
        mod.addAnonymousImport(b.fmt("{s}.spv", .{name}), .{ .root_source_file = compileShader(b, name) });
    }
    return mod;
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
