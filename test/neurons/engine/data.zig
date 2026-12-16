// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/data.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const shuffle = @import("zneuro").data.shuffle;
const shuffleIndex = @import("zneuro").data.shuffleIndex;
const split = @import("zneuro").data.split;
const Rows = @import("zneuro").data.Rows;
const augment = @import("zneuro").data.augment;
const Replay = @import("zneuro").data.Replay;
const Encoding = @import("zneuro").data.Encoding;

test "shuffleIndex follows shuffle: the same seed gives the order shuffle applied" {
    const rows = 50;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    for (0..rows) |i| {
        x[2 * i] = @floatFromInt(i);
        x[2 * i + 1] = -@as(f32, @floatFromInt(i));
        y[i] = @floatFromInt(i * 10);
    }
    const before = x;
    var p1: std.Random.DefaultPrng = .init(42);
    shuffle(p1.random(), &x, &y, 2, 1, rows);
    var order: [rows]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    var p2: std.Random.DefaultPrng = .init(42);
    shuffleIndex(p2.random(), &order);
    for (order, 0..) |o, i| {
        try std.testing.expectEqual(before[2 * o], x[2 * i]);
        try std.testing.expectEqual(before[2 * o + 1], x[2 * i + 1]);
    }
}

test "encoding: identity passes through; fourier scales to [-1, 1] then adds the bands" {
    const a = std.testing.allocator;
    const x = [_]f32{ 0, 5, 10, 5, 5, 5 }; // 3 rows of 2 columns; column 1 constant
    var id = try Encoding.fit(a, 2, 0, &x, 3);
    defer id.deinit(a);
    var o2: [2]f32 = undefined;
    id.apply(x[0..2], &o2);
    try std.testing.expectEqualSlices(f32, x[0..2], &o2);
    var e = try Encoding.fit(a, 2, 2, &x, 3);
    defer e.deinit(a);
    try std.testing.expectEqual(10, e.width());
    var o: [10]f32 = undefined;
    e.apply(&.{ 10, 5 }, &o);
    // Column 0 at its top: u = 1, sin(π) ≈ 0, cos(π) = -1, sin(2π) ≈ 0, cos(2π) = 1.
    try std.testing.expectApproxEqAbs(1, o[0], 1e-6);
    try std.testing.expectApproxEqAbs(0, o[1], 1e-5);
    try std.testing.expectApproxEqAbs(-1, o[2], 1e-6);
    try std.testing.expectApproxEqAbs(0, o[3], 1e-5);
    try std.testing.expectApproxEqAbs(1, o[4], 1e-6);
    // The constant column becomes 0 (cos 0 = 1).
    try std.testing.expectEqual(0, o[5]);
    try std.testing.expectEqual(1, o[7]);
    e.apply(&.{ 5, 5 }, &o);
    try std.testing.expectApproxEqAbs(0, o[0], 1e-6);
    try std.testing.expectError(error.TooManyBands, Encoding.fit(a, 2, 17, &x, 3));
}

test "shuffle keeps each row's inputs and targets together and mixes the order" {
    var x: [100 * 2]f32 = undefined;
    var y: [100]f32 = undefined;
    for (0..100) |i| {
        x[2 * i] = @floatFromInt(i);
        x[2 * i + 1] = @floatFromInt(i * 10);
        y[i] = @floatFromInt(i);
    }
    var prng: std.Random.DefaultPrng = .init(1);
    shuffle(prng.random(), &x, &y, 2, 1, 100);
    var moved: usize = 0;
    var seen: [100]bool = @splat(false);
    for (0..100) |i| {
        try std.testing.expectEqual(x[2 * i], y[i]);
        try std.testing.expectEqual(x[2 * i] * 10, x[2 * i + 1]);
        seen[@trunc(y[i])] = true;
        moved += @intFromBool(y[i] != @as(f32, @floatFromInt(i)));
    }
    for (seen) |s| try std.testing.expect(s);
    try std.testing.expect(moved > 80);
}

test "split: slices, held part last" {
    const x = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const y = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const s = split(&x, &y, 1, 1, 10, 0.2);
    try std.testing.expectEqual(8, s.train_rows);
    try std.testing.expectEqual(2, s.held_rows);
    try std.testing.expectEqualSlices(f32, &.{ 8, 9 }, s.held_x);
}

test "augment: the original rows, then each map's copy" {
    const a = std.testing.allocator;
    // Rows of 3 inputs, 2 targets; one map reverses inputs and swaps targets.
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const y = [_]f32{ 10, 20, 30, 40 };
    var d = try augment(a, &x, &y, 3, 2, 2, &.{.{ .in = &.{ 2, 1, 0 }, .out = &.{ 1, 0 } }});
    defer d.deinit(a);
    try std.testing.expectEqual(4, d.rows);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6, 3, 2, 1, 6, 5, 4 }, d.x);
    try std.testing.expectEqualSlices(f32, &.{ 10, 20, 30, 40, 20, 10, 40, 30 }, d.y);
}

test "replay keeps the last N rounds, oldest first, and frees the rest" {
    const a = std.testing.allocator;
    var rp: Replay = .init(2, 1, 1);
    defer rp.deinit(a);
    for (0..4) |i| {
        const v: f32 = @floatFromInt(i);
        try rp.add(a, &.{ v, v }, &.{ v, v }, 2);
    }
    try std.testing.expectEqual(4, rp.count());
    var d = try rp.assemble(a);
    defer d.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{ 2, 2, 3, 3 }, d.x);
}
