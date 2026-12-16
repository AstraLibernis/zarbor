// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/reference.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const conv = @import("zneuro").conv;
const Math = @import("zneuro").reference.Math;
const Trainer = @import("zneuro").reference.Trainer;

fn gradCheck(s: Spec, seed: u64) !void {
    return gradCheckDrop(s, seed, .{});
}

/// A fixed mask makes the dropped network an ordinary function of its
/// parameters, so finite differences check its gradient too.
fn gradCheckDrop(s: Spec, seed: u64, drop: spec_mod.Drop) !void {
    const M64 = Math(f64);
    const a = std.testing.allocator;
    const pc = s.paramCount();
    const p32 = try a.alloc(f32, pc);
    defer a.free(p32);
    spec_mod.initParams(s, seed, p32);
    const params = try a.alloc(f64, pc);
    defer a.free(params);
    for (params, p32) |*d, f| d.* = f;
    // Biases away from zero so ReLU kinks are not hit by the probe.
    for (0..s.layers.len) |l| for (params[s.biasOffset(l)..][0..s.biasCount(l)]) |*b| {
        b.* = 0.1;
    };

    const rows = 5;
    const n_out = s.outputs();
    var prng: std.Random.DefaultPrng = .init(seed ^ 0x5eed);
    const x = try a.alloc(f64, rows * s.inputs);
    defer a.free(x);
    const y = try a.alloc(f64, rows * n_out);
    defer a.free(y);
    for (x) |*v| v.* = prng.random().float(f64) * 2 - 1;
    for (y) |*v| v.* = prng.random().float(f64);

    const grad = try a.alloc(f64, pc);
    defer a.free(grad);
    @memset(grad, 0);
    const scratch = try a.alloc(f64, 2 * s.totalWidth());
    defer a.free(scratch);
    const dummy = try a.alloc(f64, pc);
    defer a.free(dummy);
    _ = M64.lossGradDrop(s, params, x, y, rows, grad, scratch, drop);

    const h = 1e-6;
    var worst: f64 = 0;
    for (0..pc) |i| {
        const keep = params[i];
        params[i] = keep + h;
        const up = M64.lossGradDrop(s, params, x, y, rows, dummy, scratch, drop);
        params[i] = keep - h;
        const down = M64.lossGradDrop(s, params, x, y, rows, dummy, scratch, drop);
        params[i] = keep;
        const numeric = (up - down) / (2 * h);
        const err = @abs(numeric - grad[i]) / @max(1e-6, @abs(numeric) + @abs(grad[i]));
        worst = @max(worst, err);
    }
    try std.testing.expect(worst < 1e-5);
}

test "gradients match finite differences: tanh and ReLU layers, squared error" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 6, .act = .tanh }, .{ .width = 5, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse };
    try gradCheck(s, 1);
    try gradCheck(s, 2);
}

test "gradients match finite differences: leaky ReLU, sigmoid, softplus and ELU layers" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 6, .act = .leaky_relu }, .{ .width = 5, .act = .sigmoid }, .{ .width = 5, .act = .softplus }, .{ .width = 4, .act = .elu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    try gradCheck(s, 1);
    try gradCheck(s, 2);
    // Each bend as the output layer too (its slope enters the first delta).
    for ([_]spec_mod.Activation{ .leaky_relu, .sigmoid, .softplus, .elu }) |a| {
        const s2: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 5, .act = .tanh }, .{ .width = 2, .act = a } }, .loss = .mse };
        try gradCheck(s2, 3);
    }
}

test "gradients match finite differences: conv layers (3x3 and 1x1, odd grid), then dense" {
    const g: spec_mod.Grid = .{ .h = 5, .w = 4, .c = 2 };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convOn(g, 3, 3, .tanh),
        .convOn(g, 2, 1, .elu),
        .{ .width = 4, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 1);
    try gradCheck(s, 2);
    // A conv layer as the output, with a softmax per cell (the Life shape).
    const s2: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convOn(g, 4, 3, .sigmoid),
        .convOn(g, 2, 1, .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(20) } };
    try gradCheck(s2, 3);
    // Under a dropout mask too.
    try gradCheckDrop(s, 4, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    // Masked patches: a reach-2 star, then the row above.
    const s3: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .{ .width = g.h * g.w * 3, .act = .tanh, .conv = spec_mod.Patch.star.conv(3, 2) },
        .{ .width = g.h * g.w * 2, .act = .identity, .conv = spec_mod.Patch.above.conv(2, 1) },
    }, .loss = .mse };
    try s3.validate();
    try gradCheck(s3, 5);
    // Locally connected (every cell its own weights), masked, then shared.
    var local = spec_mod.Patch.plus.conv(3, 1);
    local.shared = false;
    const s4: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .{ .width = g.h * g.w * 3, .act = .tanh, .conv = local },
        .convOn(g, 2, 1, .identity),
    }, .loss = .mse };
    try s4.validate();
    // 20 cells x (the whole 3x3 window x 2 in x 3 out + 3 biases), then
    // the shared 1x1 (3 x 2 + 2); masked positions are stored as zeros.
    try std.testing.expectEqual(20 * (9 * 2 * 3 + 3) + (3 * 2 + 2), s4.paramCount());
    try gradCheck(s4, 6);
}

test "gradients match finite differences: volumes, solid windows (cube, faces, ball past 64 mask bits), flat windows on a volume" {
    const g: spec_mod.Grid = .{ .d = 3, .h = 4, .w = 3, .c = 2 };
    // A whole 3x3x3 cube, a ball reaching 2, a flat 3x3 on each layer, then a wall.
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, .{ .channels = 3, .k = 3, .kd = 3 }, .tanh),
        .convWith(g, spec_mod.Solid.ball.conv(2, 2), .elu),
        .convOn(g, 2, 3, .sigmoid),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 7);
    // A softmax per cell of the volume, through the 3D plus and a column.
    const s2: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, spec_mod.Solid.faces.conv(3, 1), .relu),
        .convWith(g, spec_mod.Solid.column.conv(2, 1), .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(36) } };
    try s2.validate();
    try gradCheck(s2, 8);
    // Under dropout; and locally connected corners.
    try gradCheckDrop(s, 9, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    var local = spec_mod.Solid.corners.conv(2, 1);
    local.shared = false;
    const s3: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, local, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse };
    try s3.validate();
    // 36 cells x (27 window x 2 in x 2 out + 2 biases), then the wall.
    try std.testing.expectEqual(36 * (27 * 2 * 2 + 2) + (72 * 2 + 2), s3.paramCount());
    try gradCheck(s3, 10);
}

test "volume specs: what is refused" {
    const g: spec_mod.Grid = .{ .d = 2, .h = 3, .w = 3, .c = 1 };
    const ok: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, .{ .channels = 1, .k = 3, .kd = 5 }, .identity)}, .loss = .mse };
    try ok.validate();
    // An even depth, a window deeper than 2·d + 1, a mask bit past the window.
    for ([_]spec_mod.Conv{
        .{ .channels = 1, .k = 3, .kd = 2 },
        .{ .channels = 1, .k = 3, .kd = 7 },
        .{ .channels = 1, .k = 3, .kd = 3, .mask = @as(spec_mod.Mask, 1) << 27 },
        // 7x7x7 = 343 positions: past what a mask can hold.
        .{ .channels = 1, .k = 7, .kd = 5, .mask = 1 },
    }) |cv| {
        const bad: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, cv, .identity)}, .loss = .mse };
        try std.testing.expectError(error.BadConv, bad.validate());
    }
    const zero: spec_mod.Grid = .{ .d = 0, .h = 3, .w = 3, .c = 1 };
    try std.testing.expectError(error.BadGrid, zero.check());
}

test "gradients match finite differences: hubs (flat and volume, stacked, softmax per cell, dropout, unshared)" {
    const g: spec_mod.Grid = .{ .d = 2, .h = 3, .w = 4, .c = 2 };
    // A hub on a cube, then a hub on a 1x1 reading 3 channels, then a wall.
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, .{ .channels = 3, .k = 3, .kd = 3, .hub = true }, .tanh),
        .convWith(g, .{ .channels = 2, .k = 1, .hub = true }, .elu),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 11);
    try gradCheckDrop(s, 12, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    // Flat, masked, a softmax per cell.
    const f: spec_mod.Grid = .{ .h = 4, .w = 5, .c = 1 };
    const s2: Spec = .{ .inputs = f.size(), .grid = f, .layers = &.{
        .convWith(f, .{ .channels = 3, .k = 3, .mask = spec_mod.Patch.plus.mask(1), .hub = true }, .relu),
        .convOn(f, 2, 1, .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(20) } };
    try s2.validate();
    try gradCheck(s2, 13);
    // Unshared with a hub: every cell its own hub weights too.
    const s3: Spec = .{ .inputs = f.size(), .grid = f, .layers = &.{
        .convWith(f, .{ .channels = 2, .k = 3, .shared = false, .hub = true }, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse };
    try s3.validate();
    // 20 cells x (2 out x (9 + 1 hub) + 2 biases), then the wall.
    try std.testing.expectEqual(20 * (2 * 10 + 2) + (40 * 2 + 2), s3.paramCount());
    try gradCheck(s3, 14);
}

fn cellGroups(comptime cells: u32) [cells]spec_mod.Group {
    var out: [cells]spec_mod.Group = undefined;
    for (&out, 0..) |*o, i| o.* = .{ .start = @intCast(2 * i), .len = 2 };
    return out;
}

test "conv specs: layout, and what is refused" {
    const g: spec_mod.Grid = .{ .h = 3, .w = 3, .c = 1 };
    const s: Spec = .{ .inputs = 9, .grid = g, .layers = &.{ .convOn(g, 4, 3, .relu), .{ .width = 2, .act = .identity } }, .loss = .mse };
    try s.validate();
    // 3*3*1*4 weights + 4 biases, then 36*2 + 2.
    try std.testing.expectEqual(40, s.biasOffset(0) + s.biasCount(0));
    try std.testing.expectEqual(40 + 74, s.paramCount());
    const after: Spec = .{ .inputs = 9, .grid = g, .layers = &.{ .{ .width = 9, .act = .relu }, .convOn(g, 1, 3, .identity) }, .loss = .mse };
    try std.testing.expectError(error.ConvAfterDense, after.validate());
    const no_grid: Spec = .{ .inputs = 9, .layers = &.{.convOn(g, 1, 3, .identity)}, .loss = .mse };
    try std.testing.expectError(error.BadGrid, no_grid.validate());
    const even: Spec = .{ .inputs = 9, .grid = g, .layers = &.{.convOn(g, 1, 2, .identity)}, .loss = .mse };
    try std.testing.expectError(error.BadConv, even.validate());
}

test "gradients match finite differences under a dropout mask" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 9, .act = .tanh }, .{ .width = 8, .act = .sigmoid }, .{ .width = 7, .act = .elu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    for ([_]f32{ 0.2, 0.5 }) |rate| {
        const d = spec_mod.Drop.of(.{ .dropout = rate }, 11, 0, 3);
        try gradCheckDrop(s, 1, d);
        try gradCheckDrop(s, 2, d);
    }
}

test "dropout: the output layer is never dropped, hidden units are, and kept ones are scaled" {
    const M = Math(f64);
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 50, .act = .identity }, .{ .width = 40, .act = .identity } }, .loss = .mse };
    var params: [s.paramCount()]f64 = undefined;
    var p32: [s.paramCount()]f32 = undefined;
    spec_mod.initParams(s, 4, &p32);
    for (&params, p32) |*d, f| d.* = f;
    // Biases of 1 so no output is zero by chance.
    for (s.layers, 0..) |layer, l| @memset(params[s.biasOffset(l)..][0..layer.width], 1);
    const x = [_]f64{ 0.3, -0.2, 0.1 };
    var plain: [s.totalWidth()]f64 = undefined;
    var dropped: [s.totalWidth()]f64 = undefined;
    M.forward(s, &params, &x, &plain);
    const d = spec_mod.Drop.of(.{ .dropout = 0.5 }, 9, 0, 0);
    M.forwardDrop(s, &params, &x, &dropped, d, 0);
    var zeros: usize = 0;
    for (plain[0..50], dropped[0..50]) |a, b| {
        if (b == 0) zeros += 1 else try std.testing.expectApproxEqRel(2 * a, b, 1e-12);
    }
    try std.testing.expect(zeros > 10 and zeros < 40);
    for (dropped[50..]) |o| try std.testing.expect(o != 0);
}

test "gradients match finite differences: softmax over groups with soft targets" {
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 3 }, .{ .start = 3, .len = 4 } };
    const s: Spec = .{ .inputs = 5, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 7, .act = .identity } }, .loss = .{ .softmax_groups = &groups } };
    try gradCheck(s, 3);
}

test "a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 5, .layers = &.{ .{ .width = 9, .act = .tanh }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    var x: [30 * 5]f32 = undefined;
    var y: [30 * 2]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(4);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, s, &lrs, 7, .{});
    defer all.deinit();
    all.setData(&x, &y, 30);
    var l3: [3]f32 = undefined;
    try all.train(5, 8, &l3);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        one.setData(&x, &y, 30);
        var l1: [1]f32 = undefined;
        try one.train(5, 8, &l1);
        try std.testing.expectEqualSlices(f32, one.params, all.params[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "training lowers the loss on a learnable problem" {
    // y = sum of inputs, a linear target a small network learns quickly.
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 64;
    var x: [rows * 3]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(9);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (x[r * 3 ..][0..3]) |*v| {
            v.* = prng.random().float(f32) - 0.5;
            sum += v.*;
        }
        y[r] = sum;
    }
    var t: Trainer = try .init(a, s, &.{ 0.01, 0.0 }, 7, .{});
    defer t.deinit();
    t.setData(&x, &y, rows);
    var first: [2]f32 = undefined;
    var last: [2]f32 = undefined;
    try t.train(1, 16, &first);
    try t.train(400, 16, &last);
    try std.testing.expect(last[0] < first[0] * 0.1);
    // Network 1 has learning rate 0: its parameters never move.
    var fresh: [s.paramCount()]f32 = undefined;
    spec_mod.initParams(s, 8, &fresh);
    try std.testing.expectEqualSlices(f32, &fresh, t.params[s.paramCount()..][0..s.paramCount()]);
}
