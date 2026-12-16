// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/recipe.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Recipe = @import("zneuro").recipe.Recipe;
const specFor = @import("zneuro").recipe.specFor;
const train = @import("zneuro").recipe.train;

test "recipe: trains, keeps the caller's rows, predicts through its encoding" {
    const a = std.testing.allocator;
    // y = x0 * x1 on a grid: smooth, learnable.
    const rows = 400;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    for (0..rows) |i| {
        x[2 * i] = @as(f32, @floatFromInt(i % 20)) / 10 - 1;
        x[2 * i + 1] = @as(f32, @floatFromInt(i / 20)) / 10 - 1;
        y[i] = x[2 * i] * x[2 * i + 1];
    }
    const keep = x;
    for ([_]u32{ 0, 3 }) |bands| {
        var tr = try train(a, std.testing.io, .{ .layers = &.{ 32, 32 }, .steps = 3000, .fourier = bands }, .mse, &x, &y, 2, 1, rows, .{});
        defer tr.deinit(a);
        try std.testing.expectEqualSlices(f32, &keep, &x);
        try std.testing.expectEqual(2 * (1 + 2 * bands), tr.spec.inputs);
        var p: [rows]f32 = undefined;
        try tr.predict(a, &x, rows, &p);
        var se: f32 = 0;
        for (p, y) |pi, yi| se += (pi - yi) * (pi - yi);
        try std.testing.expect(se / rows < 0.01);
        try std.testing.expect(tr.held().held_rows == 40);
        // `order` names each training-order row's own row.
        for (tr.order, 0..) |o, i| try std.testing.expectEqual(y[o], tr.y[i]);
    }
}

test "runs: member p of a population is exactly the lone run with seed + p" {
    const a = std.testing.allocator;
    const rows = 200;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(11);
    for (0..rows) |i| {
        x[2 * i] = prng.random().float(f32) * 2 - 1;
        x[2 * i + 1] = prng.random().float(f32) * 2 - 1;
        y[i] = x[2 * i] * x[2 * i + 1] + 0.3 * (prng.random().float(f32) - 0.5);
    }
    const base: Recipe = .{ .layers = &.{ 24, 24 }, .steps = 4000, .batch = 16, .check_every = 50, .patience = 3, .holdout = 0.2, .seed = 40, .lr = 0.01 };
    var all_r = base;
    all_r.runs = 3;
    var all = try train(a, std.testing.io, all_r, .mse, &x, &y, 2, 1, rows, .{});
    defer all.deinit(a);
    try std.testing.expect(all.independent and all.networks == 3);
    var differ = false;
    for (0..3) |p| {
        var one_r = base;
        one_r.seed = base.seed + p;
        one_r.shuffle_seed = base.seed;
        var one = try train(a, std.testing.io, one_r, .mse, &x, &y, 2, 1, rows, .{});
        defer one.deinit(a);
        const m = all.member(p);
        try std.testing.expectEqualSlices(f32, one.params, m.params);
        try std.testing.expectEqual(one.report.best_step, m.report.best_step);
        if (m.report.best_step != all.member(0).report.best_step) differ = true;
        // The view predicts like the lone run.
        var p1: [rows]f32 = undefined;
        var p2: [rows]f32 = undefined;
        try one.predict(a, &x, rows, &p1);
        try m.predict(a, &x, rows, &p2);
        try std.testing.expectEqualSlices(f32, &p1, &p2);
    }
    // The runs really were separate: they stopped at different steps.
    try std.testing.expect(differ);
    try std.testing.expectError(error.RunsAndEnsemble, train(a, std.testing.io, .{ .runs = 2, .ensemble = 2 }, .mse, &x, &y, 2, 1, rows, .{}));
}

test "hub_blocks: the hub on the first N blocks only; 0 keeps it on every block" {
    const a = std.testing.allocator;
    const g: spec_mod.Grid = .{ .h = 1, .w = 4, .c = 3 };
    for ([_]struct { n: u32, want: [3]bool }{
        .{ .n = 0, .want = .{ true, true, true } },
        .{ .n = 1, .want = .{ true, false, false } },
        .{ .n = 2, .want = .{ true, true, false } },
    }) |case| {
        const s = try specFor(a, .{ .grid = g, .blocks = &.{ 5, 5, 5 }, .layers = &.{}, .block_k = 1, .block_hub = true, .hub_blocks = case.n }, .mse, 12, 4);
        defer a.free(s.layers);
        for (case.want, 0..) |want, i| try std.testing.expectEqual(want, s.layers[i].conv.?.hub);
    }
}
