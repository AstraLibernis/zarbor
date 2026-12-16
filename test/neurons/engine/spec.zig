// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/spec.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Conv = @import("zneuro").spec.Conv;
const Patch = @import("zneuro").spec.Patch;
const Grid = @import("zneuro").spec.Grid;
const max_width = @import("zneuro").spec.max_width;
const Group = @import("zneuro").spec.Group;
const Spec = @import("zneuro").spec.Spec;
const Adam = @import("zneuro").spec.Adam;
const Drop = @import("zneuro").spec.Drop;
const initParams = @import("zneuro").spec.initParams;

test "a grid too big to multiply out is refused before anything overflows" {
    try std.testing.expectError(error.BadGrid, (Grid{ .h = 70000, .w = 70000, .c = 1 }).check());
    try std.testing.expectError(error.BadGrid, (Grid{ .h = 0, .w = 4, .c = 1 }).check());
    try (Grid{ .h = 64, .w = 64, .c = 3 }).check();
    const wide: Spec = .{ .inputs = 2, .layers = &.{.{ .width = max_width + 1, .act = .identity }}, .loss = .mse };
    try std.testing.expectError(error.TooWide, wide.validate());
}

test "dropout masks drop about the asked share, and differ by step, row and seed" {
    const cfg: Adam = .{ .dropout = 0.3 };
    const d = Drop.of(cfg, 5, 0, 0);
    var dropped: usize = 0;
    const n = 100_000;
    for (0..n) |i| {
        if (!d.keep(@intCast(i / 100), @intCast(i % 100))) dropped += 1;
    }
    const share = @as(f64, @floatFromInt(dropped)) / n;
    try std.testing.expect(@abs(share - 0.3) < 0.01);
    var differ: [3]usize = @splat(0);
    for (0..1000) |u| {
        const unit: u32 = @intCast(u);
        if (d.keep(0, unit) != Drop.of(cfg, 5, 0, 1).keep(0, unit)) differ[0] += 1;
        if (d.keep(0, unit) != d.keep(1, unit)) differ[1] += 1;
        if (d.keep(0, unit) != Drop.of(cfg, 5, 1, 0).keep(0, unit)) differ[2] += 1;
    }
    // Independent masks at 0.3 disagree on 2 * 0.3 * 0.7 = 42% of units.
    for (differ) |c| try std.testing.expect(c > 330 and c < 510);
    // Off keeps everything; the rate must be below 1.
    try std.testing.expect(Drop.of(.{}, 5, 0, 0).keep(3, 4));
    try std.testing.expectError(error.BadDropout, (Adam{ .dropout = 1 }).check());
    try std.testing.expectError(error.BadDropout, (Adam{ .dropout = -0.1 }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .beta2 = 1 }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .eps = 0 }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .momentum = std.math.nan(f32) }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .weight_decay = -1 }).check());
}

test "layout offsets tile the parameter block" {
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    try s.validate();
    try std.testing.expectEqual(@as(usize, 0), s.weightOffset(0));
    try std.testing.expectEqual(@as(usize, 12), s.biasOffset(0));
    try std.testing.expectEqual(@as(usize, 16), s.weightOffset(1));
    try std.testing.expectEqual(@as(usize, 24), s.biasOffset(1));
    try std.testing.expectEqual(@as(usize, 26), s.paramCount());
}

test "invalid specs are refused" {
    try std.testing.expectError(error.NoLayers, (Spec{ .inputs = 2, .layers = &.{}, .loss = .mse }).validate());
    const groups = [_]Group{.{ .start = 1, .len = 2 }};
    const relu_last: Spec = .{ .inputs = 2, .layers = &.{.{ .width = 3, .act = .relu }}, .loss = .{ .softmax_groups = &groups } };
    try std.testing.expectError(error.SoftmaxNeedsIdentity, relu_last.validate());
    const too_far = [_]Group{.{ .start = 2, .len = 2 }};
    const bad: Spec = .{ .inputs = 2, .layers = &.{.{ .width = 3, .act = .identity }}, .loss = .{ .softmax_groups = &too_far } };
    try std.testing.expectError(error.BadGroup, bad.validate());
}

test "initialisation is deterministic and within its limits" {
    const s: Spec = .{ .inputs = 8, .layers = &.{ .{ .width = 16, .act = .relu }, .{ .width = 4, .act = .tanh } }, .loss = .mse };
    var a: [s.paramCount()]f32 = undefined;
    var b: [s.paramCount()]f32 = undefined;
    initParams(s, 42, &a);
    initParams(s, 42, &b);
    try std.testing.expectEqualSlices(f32, &a, &b);
    const lim0 = @sqrt(6.0 / 8.0);
    for (a[0..s.biasOffset(0)]) |x| try std.testing.expect(@abs(x) <= lim0);
    for (a[s.biasOffset(0)..s.weightOffset(1)]) |x| try std.testing.expectEqual(@as(f32, 0), x);
    initParams(s, 43, &b);
    try std.testing.expect(!std.mem.eql(f32, &a, &b));
}

test "an unshared masked block: every cell's copy starts with its masked weights at zero" {
    const g: Grid = .{ .h = 3, .w = 4, .c = 2 };
    const cv: Conv = .{ .channels = 3, .k = 3, .mask = Patch.plus.mask(1), .shared = false };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, cv, .relu)}, .loss = .mse };
    var params: [12 * (9 * 2 * 3 + 3)]f32 = undefined;
    try std.testing.expectEqual(params.len, s.paramCount());
    initParams(s, 5, &params);
    const per = 9 * 2 * 3;
    for (0..12) |copy| for (0..3) |co| for (0..3) |ky| for (0..3) |kx| for (0..2) |ci| {
        const v = params[copy * per + ((co * 3 + ky) * 3 + kx) * 2 + ci];
        if (cv.sees(ky, kx)) try std.testing.expect(v != 0) else try std.testing.expectEqual(0, v);
    };
}
