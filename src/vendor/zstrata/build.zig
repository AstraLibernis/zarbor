// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The zstrata library on its own: the `zstrata` module (pool, sorts, SIMD, big buffers, host,
//! CPUID, notes) and the `gpu` module (the Vulkan layer). The measuring programs under
//! ../measure use it through this file like any other project.
//!
//!     zig build test        the library's tests (`gpu`'s need a Vulkan device)
//!     zig build test-cpu    only the `zstrata` module's tests (no GPU needed)
//!     zig build fold -- DEST    copy this folder into a project, with a STAMP (stamp.zig)
//!
//! A project with a folded copy runs the stamp check from its own build.zig:
//!
//!     const zdep = b.dependency("zstrata", .{ .target = target, .optimize = optimize });
//!     b.getInstallStep().dependOn(@import("zstrata").addStampCheck(b, zdep));
//!
//! or, when the project builds the modules from the copy itself, `addStampCheckDir(b, b.path(COPY))`.
//!
//! It needs nothing outside this folder: the Vulkan bindings are the pinned, read copy in
//! vulkan/ (see vulkan/README.md), so a build downloads nothing.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Needs nothing but std.
    const lib = b.addModule("zstrata", .{
        .root_source_file = b.path("lib.zig"),
        .target = target,
        .optimize = optimize,
    });
    const lib_tests = b.addRunArtifact(b.addTest(.{ .root_module = lib }));
    b.step("test-cpu", "Run the `zstrata` module's tests (no GPU needed)").dependOn(&lib_tests.step);

    const test_step = b.step("test", "Run all of the library's tests (CPU and GPU)");
    test_step.dependOn(&lib_tests.step);

    // The Vulkan layer, and the `vulkan` bindings it is built with, so a project that uses it
    // shares one copy of both.
    const vulkan = b.addModule("vulkan", .{
        .root_source_file = b.path("vulkan/vk.zig"),
        .target = target,
        .optimize = optimize,
    });
    const gpu = b.addModule("gpu", .{
        .root_source_file = b.path("gpu.zig"),
        .target = target,
        .optimize = optimize,
        // libc so std.DynLib uses the system loader (dlopen) to open libvulkan.
        .link_libc = true,
        .imports = &.{ .{ .name = "vulkan", .module = vulkan }, .{ .name = "zstrata", .module = lib } },
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gpu })).step);

    // Folding (stamp.zig): built for the machine that runs the build, whatever the target.
    const stamp_mod = b.createModule(.{ .root_source_file = b.path("stamp.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const stamp = b.addExecutable(.{ .name = "stamp", .root_module = stamp_mod });
    b.installArtifact(stamp);
    const fold = b.addRunArtifact(stamp);
    fold.setCwd(b.path("."));
    fold.addArg("fold");
    fold.addPassthruArgs();
    b.step("fold", "Copy this folder into a project with a STAMP: zig build fold -- DEST").dependOn(&fold.step);
    lib_tests.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = stamp_mod })).step);
}

/// The stamp check for a project that holds a folded copy of this library as dependency `dep`:
/// fails when the copy was edited, notes when zstrata's lib/ has moved on (stamp.zig).
pub fn addStampCheck(b: *std.Build, dep: *std.Build.Dependency) *std.Build.Step {
    return addStampCheckDir(b, dep.path("."));
}

/// The same check for a copy at `dir` that the project builds from its own files rather than
/// through a dependency (its build makes the modules from the copy's files).
pub fn addStampCheckDir(b: *std.Build, dir: std.Build.LazyPath) *std.Build.Step {
    const stamp = b.addExecutable(.{ .name = "zstrata-stamp", .root_module = b.createModule(.{
        .root_source_file = dir.path(b, "stamp.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    }) });
    const run = b.addRunArtifact(stamp);
    run.addArg("check");
    run.addDirectoryArg(dir);
    run.has_side_effects = true;
    return &run.step;
}
