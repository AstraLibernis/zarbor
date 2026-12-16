// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/cpu.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Spec = spec_mod.Spec;
const Allocator = std.mem.Allocator;
const Pool = @import("zneuro").cpu.Pool;
const Trainer = @import("zneuro").cpu.Trainer;
const reference = @import("zneuro").reference;

const Case = struct { spec: Spec, rows: usize, batch: usize, steps: usize };

const conv_grid: spec_mod.Grid = .{ .h = 5, .w = 6, .c = 2 };

const vol_grid: spec_mod.Grid = .{ .d = 3, .h = 4, .w = 3, .c = 2 };

fn makeData(a: Allocator, s: Spec, rows: usize, seed: u64) !struct { x: []f32, y: []f32 } {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const x = try a.alloc(f32, rows * s.inputs);
    const y = try a.alloc(f32, rows * s.outputs());
    for (x) |*v| v.* = r.float(f32) * 2 - 1;
    for (y) |*v| v.* = r.float(f32);
    return .{ .x = x, .y = y };
}

fn expectClose(want: []const f32, got: []const f32, rel: f32) !void {
    for (want, got) |w, g| {
        if (@abs(w - g) > rel * @max(@abs(w), 1e-2)) {
            std.debug.print("want {d} got {d}\n", .{ w, g });
            return error.TestExpectedApproxEqRel;
        }
    }
}

test "matches the reference: odd widths, partial chunks, both losses" {
    const a = std.testing.allocator;
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 5 }, .{ .start = 5, .len = 9 } };
    const cases = [_]Case{
        .{ .spec = .{ .inputs = 13, .layers = &.{ .{ .width = 37, .act = .tanh }, .{ .width = 20, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 50, .batch = 21, .steps = 3 },
        .{ .spec = .{ .inputs = 64, .layers = &.{ .{ .width = 48, .act = .relu }, .{ .width = 14, .act = .identity } }, .loss = .{ .softmax_groups = &groups } }, .rows = 40, .batch = 40, .steps = 3 },
        .{ .spec = .{ .inputs = 11, .layers = &.{ .{ .width = 33, .act = .leaky_relu }, .{ .width = 18, .act = .sigmoid }, .{ .width = 17, .act = .softplus }, .{ .width = 16, .act = .elu }, .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 45, .batch = 19, .steps = 3 },
        // Conv blocks on a 5x6 grid of 2 channels, then a wall; a batch of
        // two chunks, the second partial.
        .{ .spec = .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{ .convOn(conv_grid, 4, 3, .relu), .convOn(conv_grid, 3, 1, .tanh), .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
        // Locally connected (every cell its own weights), masked, under a shared 1x1.
        .{ .spec = .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{
            .convWith(conv_grid, .{ .channels = 3, .k = 3, .mask = spec_mod.Patch.x.mask(1), .shared = false }, .relu),
            .convOn(conv_grid, 2, 1, .identity),
        }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
        // A volume (3 boards deep): a 3D plus, a whole 3x3x3 cube, a ball
        // reaching 2 (mask bits past 64), then a wall.
        .{ .spec = .{ .inputs = vol_grid.size(), .grid = vol_grid, .layers = &.{
            .convWith(vol_grid, spec_mod.Solid.faces.conv(4, 1), .relu),
            .convWith(vol_grid, .{ .channels = 3, .k = 3, .kd = 3 }, .tanh),
            .convWith(vol_grid, spec_mod.Solid.ball.conv(2, 2), .elu),
            .{ .width = 3, .act = .identity },
        }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
        // Hubs: a cube with a hub, a 1x1 with a hub, then a wall.
        .{ .spec = .{ .inputs = vol_grid.size(), .grid = vol_grid, .layers = &.{
            .convWith(vol_grid, .{ .channels = 4, .k = 3, .kd = 3, .hub = true }, .relu),
            .convWith(vol_grid, .{ .channels = 3, .k = 1, .hub = true }, .tanh),
            .{ .width = 3, .act = .identity },
        }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
        // Locally connected solid edges on a volume, under a flat 1x1 slab.
        .{ .spec = .{ .inputs = vol_grid.size(), .grid = vol_grid, .layers = &.{
            .convWith(vol_grid, .{ .channels = 2, .k = 3, .kd = 3, .mask = spec_mod.Solid.edges.mask(1), .shared = false }, .relu),
            .convOn(vol_grid, 3, 1, .tanh),
            .{ .width = 2, .act = .identity },
        }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
    };
    for (cases) |cs| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const d = try makeData(arena.allocator(), cs.spec, cs.rows, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        var ref: reference.Trainer = try .init(a, cs.spec, &lrs, 5, .{});
        defer ref.deinit();
        var fast: Trainer = try .init(a, cs.spec, &lrs, 5, .{}, null);
        defer fast.deinit();
        ref.setData(d.x, d.y, cs.rows);
        fast.setData(d.x, d.y, cs.rows);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(cs.steps, cs.batch, &l1);
        try fast.train(cs.steps, cs.batch, &l2);
        try expectClose(ref.params, fast.params, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
        // Predictions agree too.
        var p1: [5 * 60]f32 = undefined;
        var p2: [5 * 60]f32 = undefined;
        const k = 5 * cs.spec.outputs();
        ref.predict(1, d.x[0 .. 5 * cs.spec.inputs], 5, p1[0..k]);
        fast.predict(1, d.x[0 .. 5 * cs.spec.inputs], 5, p2[0..k]);
        try expectClose(p1[0..k], p2[0..k], 1e-4);
    }
}

test "the gradient equals the reference's batch-mean gradient" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 9, .layers = &.{ .{ .width = 35, .act = .tanh }, .{ .width = 5, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const rows = 40;
    const batch = 37; // three chunks, the last one partial
    const d = try makeData(aa, s, rows, 8);
    var tr: Trainer = try .init(a, s, &.{0.01}, 2, .{}, null);
    defer tr.deinit();
    tr.setData(d.x, d.y, rows);
    var l: [1]f32 = undefined;
    try tr.train(1, batch, &l);
    const got = try aa.alloc(f32, s.paramCount());
    tr.lastGrad(0, got);

    const params = try aa.alloc(f32, s.paramCount());
    spec_mod.initParams(s, 2, params);
    const xb = try aa.alloc(f32, batch * s.inputs);
    const yb = try aa.alloc(f32, batch * s.outputs());
    reference.fillBatch(s, d.x, d.y, rows, 0, batch, xb, yb);
    const want = try aa.alloc(f32, s.paramCount());
    @memset(want, 0);
    const scratch = try aa.alloc(f32, 2 * s.totalWidth());
    _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
    try expectClose(want, got, 1e-3);
}

test "a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 11, .layers = &.{ .{ .width = 23, .act = .relu }, .{ .width = 4, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const d = try makeData(arena.allocator(), s, 60, 3);
    const all_lrs = [_]f32{ 0.02, 0.005, 0.01, 0.03, 0.001, 0.015, 0.007, 0.002 };
    const pool = try Pool.init(a, 4);
    defer pool.deinit();
    // 3, 4 and 8 networks (4 and up once broke), one chunk and several.
    for ([_]usize{ 3, 4, 8 }) |np| for ([_]usize{ 20, 50 }) |batch| {
        const lrs = all_lrs[0..np];
        var all: Trainer = try .init(a, s, lrs, 7, .{}, pool);
        defer all.deinit();
        all.setData(d.x, d.y, 60);
        var ln: [8]f32 = undefined;
        try all.train(6, batch, ln[0..np]);
        for (lrs, 0..) |lr, p| {
            var one: Trainer = try .init(a, s, &.{lr}, 7 + p, .{}, pool);
            defer one.deinit();
            one.setData(d.x, d.y, 60);
            var l1: [1]f32 = undefined;
            try one.train(6, batch, &l1);
            try std.testing.expectEqualSlices(f32, one.params, all.params[p * s.paramCount() ..][0..s.paramCount()]);
            try std.testing.expectEqual(l1[0], ln[p]);
        }
    };
}

test "bit-identical at 1, 3 and 16 threads, walls and blocks" {
    const a = std.testing.allocator;
    const specs = [_]Spec{
        .{ .inputs = 33, .layers = &.{ .{ .width = 70, .act = .tanh }, .{ .width = 9, .act = .identity } }, .loss = .mse },
        .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{ .convOn(conv_grid, 5, 3, .relu), .{ .width = 4, .act = .identity } }, .loss = .mse },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const d = try makeData(arena.allocator(), s, 300, 4);
        const lrs = [_]f32{ 0.01, 0.02, 0.005 };
        var first: ?[]f32 = null;
        for ([_]u32{ 1, 3, 16 }) |threads| {
            const pool = try Pool.init(a, threads);
            defer pool.deinit();
            var tr: Trainer = try .init(a, s, &lrs, 9, .{}, pool);
            defer tr.deinit();
            tr.setData(d.x, d.y, 300);
            var loss: [3]f32 = undefined;
            try tr.train(25, 100, &loss);
            if (first) |f| {
                try std.testing.expectEqualSlices(f32, f, tr.params);
            } else first = try arena.allocator().dupe(f32, tr.params);
        }
    }
}
