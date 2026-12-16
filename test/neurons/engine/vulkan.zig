// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/vulkan.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const gpu = @import("zneuro").vulkan.gpu;
const Device = @import("zneuro").vulkan.Device;
const axpy = @import("zneuro").vulkan.axpy;

test "the card computes a * x + y exactly like the CPU" {
    const a = std.testing.allocator;
    const d = Device.init(a) catch |err| {
        std.log.warn("no Vulkan device ({s}); skipping the GPU smoke test", .{@errorName(err)});
        return error.SkipZigTest;
    };
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    var x: [1000]f32 = undefined;
    var y: [1000]f32 = undefined;
    var want: [1000]f32 = undefined;
    for (&x, &y, &want, 0..) |*xi, *yi, *w, i| {
        xi.* = @floatFromInt(i);
        yi.* = 0.5 * @as(f32, @floatFromInt(i % 7));
        w.* = 3.0 * xi.* + yi.*;
    }
    try axpy(d, 3.0, &x, &y);
    // One multiply-add per element; the card may fuse it, so allow one rounding.
    for (y, want) |got, w| try std.testing.expectApproxEqRel(w, got, 1e-6);
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}
