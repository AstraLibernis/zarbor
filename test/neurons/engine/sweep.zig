// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/sweep.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Spec = @import("zneuro").spec.Spec;
const run = @import("zneuro").sweep.run;

test "a sweep moves past the edge toward the better rates" {
    const a = std.testing.allocator;
    // A linear target, learned in few steps: tiny rates barely move, so the
    // best of a grid of tiny rates is its top edge, and the sweep moves up.
    const s: Spec = .{ .inputs = 3, .layers = &.{.{ .width = 1, .act = .identity }}, .loss = .mse };
    var x: [64 * 3]f32 = undefined;
    var y: [64]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(4);
    for (0..64) |r| {
        var sum: f32 = 0;
        for (x[r * 3 ..][0..3]) |*v| {
            v.* = prng.random().float(f32) - 0.5;
            sum += 2 * v.*;
        }
        y[r] = sum;
    }
    const r = try run(a, std.testing.io, s, x[0 .. 48 * 3], y[0..48], 48, x[48 * 3 ..], y[48..], 16, .{
        .lrs = &.{ 1e-6, 1e-5, 1e-4 },
        .max_moves = 2,
        .steps = 200,
        .batch = 16,
    }, .{ .backend = .cpu });
    defer a.free(r.params);
    try std.testing.expect(r.grids > 1);
    try std.testing.expect(r.lr > 1e-4);
}
