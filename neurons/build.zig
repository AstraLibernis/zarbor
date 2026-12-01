// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

const std = @import("std");

/// Compute shaders in shaders/<name>.comp; each is importable as "<name>.spv".
const shaders = [_][]const u8{ "axpy", "nn_forward", "nn_loss", "nn_grad_w", "nn_delta", "nn_adam", "nn_conv_forward", "nn_conv_grad_w", "nn_conv_grad_sum", "nn_conv_delta", "nn_conv_forward_narrow", "nn_conv_delta_narrow", "nn_conv_hub_mean", "nn_conv_hub_grad" };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // The library other projects import as "zneuro".
    const mod = libModule(b, target, optimize, true);

    // Version and commit for run records (zneuro.runrec): which build trained a model.
    const build_info = b.addOptions();
    build_info.addOption([]const u8, "version", @import("build.zig.zon").version);
    build_info.addOption([]const u8, "commit", gitDescribe(b));
    const exe = b.addExecutable(.{ .name = "zneuro", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zneuro", .module = mod },
            .{ .name = "build_info", .module = build_info.createModule() },
        },
    }) });
    b.installArtifact(exe);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    // A Debug build turns validation on: find the layer as the tests do.
    useLocalLayers(b, run);
    b.step("run", "Run zneuro").dependOn(&run.step);

    // Experiments: measurements recorded in docs/PLAN.md. Always built
    // ReleaseFast, whatever -Doptimize says, so nothing is measured in
    // Debug. They find docs/history through `build_options.repo_root`,
    // wherever they are run from.
    const options = b.addOptions();
    const repo_root = b.root.root_dir.handle.realPathFileAlloc(b.graph.io, if (b.root.sub_path.len == 0) "." else b.root.sub_path, b.graph.arena) catch @panic("zneuro: cannot resolve the build root");
    options.addOption([]const u8, "repo_root", repo_root);
    options.addOption([]const u8, "version", @import("build.zig.zon").version);
    options.addOption([]const u8, "commit", gitDescribe(b));
    const fast = libModule(b, target, .ReleaseFast, false);
    const exp_imports: []const std.Build.Module.Import = &.{
        .{ .name = "zneuro", .module = fast },
        .{ .name = "build_options", .module = options.createModule() },
    };
    // Every tool is installed, not run by the build: run zig-out/bin/NAME so
    // its output streams (the build runner holds a step's output until the
    // step ends). `zig build NAME` builds one; `zig build experiments` all.
    const all_experiments = b.step("experiments", "Build every experiment without running any (zig-out/bin)");
    for (experiments) |e| {
        const tool = b.addExecutable(.{ .name = e.name, .root_module = experimentModule(b, b.fmt("experiments/{s}.zig", .{e.name}), target, .ReleaseFast, exp_imports) });
        const install = b.addInstallArtifact(tool, .{});
        b.step(e.name, b.fmt("Build: {s} (run zig-out/bin/{s} {s})", .{ e.what, e.name, e.args })).dependOn(&install.step);
        all_experiments.dependOn(&install.step);
    }

    // GPU tests open the real card and skip when there is none. In Debug the
    // validation layer is used when it can be found.
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    useLocalLayers(b, tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&tests.step);
    // Experiments' own logic, every file in one binary (experiments/tests.zig),
    // at -Doptimize like the library's tests.
    const exp_tests = b.addTest(.{ .root_module = experimentModule(b, "experiments/tests.zig", target, optimize, &.{
        .{ .name = "zneuro", .module = mod },
        .{ .name = "build_options", .module = options.createModule() },
    }) });
    test_step.dependOn(&b.addRunArtifact(exp_tests).step);

    const check = b.addTest(.{ .root_module = mod });
    b.step("check", "Type-check without running").dependOn(&check.step);

    // The capability gate: what zneuro is measured to do (src/capability.zig).
    // Always ReleaseFast, whatever -Doptimize says: it trains real networks
    // (`fast`, the experiments' module).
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

/// The measuring tools in experiments/, one executable each.
const experiments = [_]struct { name: []const u8, what: []const u8, args: []const u8 }{
    .{ .name = "allchallenges", .what = "every challenge through the runner", .args = "[cpu]" },
    .{ .name = "gradients", .what = "each knob swept against every challenge; matrix; combined settings", .args = "[KNOB | matrix | combo [dry]]" },
    .{ .name = "shapeproof", .what = "do patch shapes help?", .args = "[dropout] [dry]" },
    .{ .name = "hubgroups", .what = "a learned hub over chosen groups of rows (key=COLUMN[/STOP]): what does it find? Each record also says where it is wrong", .args = "TABLE.csv LABEL runs=DIR [key=COLUMN[/STOP]]... [arch=...] [fold_seed=N] [drop=COLUMN]... [dry]" },
    .{ .name = "shapes", .what = "network shapes on a raw table, each with a run record: does shape change what it relies on?", .args = "TABLE.csv LABEL runs=DIR [dry]" },
    .{ .name = "blocksweep", .what = "block size and batch sweeps", .args = "[size|batch] [plain|cpu]" },
    .{ .name = "blockspeed", .what = "time per step of blocks: one thread, the pool, the card; volumes", .args = "[fill | profile | volume]" },
    .{ .name = "selfplay", .what = "self-play rounds on tic-tac-toe, graded by the oracle", .args = "[window N] [games N] [explore F] [lambda F] [seeds N] [ratchet] [dry]" },
    .{ .name = "placecost", .what = "a learned cost model for placement", .args = "collect N | repeat N | fit" },
    .{ .name = "volshape", .what = "does the shape of a stack of boards matter? (3D Life)", .args = "[focus | transfer] [dry]" },
    .{ .name = "volwindow", .what = "which 3D window learns which 3D rule; data for docs/view/volumes.html", .args = "[dry]" },
    .{ .name = "volhub", .what = "does a hub help? local cube, cube + hub, two blocks + hubs, a wall on rules that need the whole volume", .args = "[dry]" },
    .{ .name = "timestack", .what = "time as the third axis: the next board from the last three, as depth or as channels", .args = "[dry]" },
    .{ .name = "tablecv", .what = "a network on a raw table (text, empty fields), scored on the five parts zarbor's cv uses, with its own-rows score beside; each record also says where it is wrong", .args = "TABLE.csv LABEL [fold_seed=N] [drop=COLUMN]... [bins=N] [fourier=N] [errors=off] [dry]" },
    .{ .name = "lifewalk", .what = "data for the Life walkthrough page (docs/view/lifewalk.html)", .args = "[DETECTORS [DECAY [SEED]]]" },
    .{ .name = "patchview", .what = "data for the patch page (docs/view/patches.html)", .args = "[BOARDS] [dry]" },
    .{ .name = "goebel", .what = "the Goebel strip packing from scored parts", .args = "[OUT.csv | formula OUT.csv]" },
};

/// An experiment's root module: `path` with zneuro and build_options.
fn experimentModule(b: *std.Build, path: []const u8, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, imports: []const std.Build.Module.Import) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = optimize, .imports = imports });
}

/// The zneuro module (pool, Vulkan layer, compiled shaders) at one optimize
/// mode; `public` registers it as the package's "zneuro" module. zstrata
/// supplies the thread pool (its `zstrata` module) and the Vulkan layer (its
/// `gpu` module, which brings the Vulkan bindings it is built with);
/// `program = false` leaves its measuring program out.
fn libModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, public: bool) *std.Build.Module {
    const zstrata = b.dependency("zstrata", .{ .target = target, .optimize = optimize, .program = false });
    const opts: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zstrata", .module = zstrata.module("zstrata") },
            .{ .name = "gpu", .module = zstrata.module("gpu") },
            // zarbor reads tables (text, quotes, empty fields) and deals folds: src/table.zig.
            .{ .name = "zarbor", .module = b.dependency("zarbor", .{ .target = target, .optimize = optimize }).module("zarbor") },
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

/// `git describe --always --dirty` of the source tree, or "unknown" (a fetched package has no
/// .git; git may be missing).
fn gitDescribe(b: *std.Build) []const u8 {
    var code: u8 = 0;
    const out = b.runAllowFail(&.{ "git", "-C", b.root.root_dir.path orelse ".", "describe", "--always", "--dirty" }, &code, .ignore) catch return "unknown";
    const trimmed = std.mem.trim(u8, out, " \r\n");
    return if (code == 0 and trimmed.len != 0) trimmed else "unknown";
}
