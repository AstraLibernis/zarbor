// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The capability gate: `zig build capability` (always ReleaseFast).
//! Unit tests check that the code computes what it says; these check what
//! zneuro can DO, by training real problems with known answers
//! (src/challenges.zig) through the one training path (src/recipe.zig).
//! Each check is a lesson measured in docs/PLAN.md, with its threshold a
//! margin below the measured value. A change that makes zneuro worse at
//! something it learned to do fails here.
//!
//! "Known limit" checks assert what zneuro can NOT yet do. When one fails
//! because the library got better, that is news: measure it, write it in
//! docs/PLAN.md, and move the limit.
//!
//! Every run is deterministic (fixed seeds; the CPU backend gives the same
//! bits at any thread count), so a threshold never flickers.

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;

const deep: []const u32 = &.{ 128, 128, 128 };

fn run(c: ch.Challenge, r: zn.recipe.Recipe) !ch.Score {
    const a = std.heap.smp_allocator;
    var set = try ch.make(a, c);
    defer set.deinit(a);
    const pool = try zn.cpu.Pool.init(a, 0);
    defer pool.deinit();
    var tr = try set.train(a, std.testing.io, r, .{ .pool = pool });
    defer tr.deinit(a);
    const sc = try ch.score(a, &set, &tr);
    std.debug.print("  {t} {d}: {d:.4}", .{ c.kind, c.level, sc.value });
    if (c.kind == .maze) std.debug.print(" (pixels {d:.4}, redrawn {})", .{ sc.pixels, sc.redrawn });
    std.debug.print(", {d} steps, {d:.1} s\n", .{ tr.report.steps, tr.secs });
    return sc;
}

test "spirals with 8 arms: at least 99% right with a small network (measured 99.65%)" {
    const sc = try run(.{ .kind = .spirals, .level = 8 }, .{ .steps = 30_000, .batch = 64 });
    try std.testing.expect(sc.value >= 0.99);
}

test "patience: the default does not stop two spirals on a plateau (99.8% at 20, 91% at 3)" {
    const sc = try run(.{ .kind = .spirals, .level = 2, .rows = 2000 }, .{});
    try std.testing.expect(sc.value >= 0.99);
}

test "a 4x4 maze is redrawn exactly, every pixel" {
    const sc = try run(.{ .kind = .maze, .level = 4 }, .{ .steps = 30_000, .batch = 64 });
    try std.testing.expect(sc.redrawn);
}

test "Fourier features: a 16x16 maze at least 98.5% of pixels (measured 99.4-99.5%)" {
    const sc = try run(.{ .kind = .maze, .level = 16 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} }, .fourier = 6 });
    try std.testing.expect(sc.pixels >= 0.985);
}

test "known limit: from raw coordinates a 16x16 maze stays below 80% of pixels (measured 69%)" {
    const sc = try run(.{ .kind = .maze, .level = 16 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} } });
    try std.testing.expect(sc.pixels < 0.80);
}

test "Fourier features: a galaxy winding 4 times within 0.12 of the variance (measured 0.038 at patience 50)" {
    const sc = try run(.{ .kind = .galaxy, .level = 8 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} }, .fourier = 6 });
    try std.testing.expect(sc.value <= 0.12);
}

test "few noisy rows: a smooth bend (sigmoid) beats ReLU (matrix: 0.060 against 0.163 of the variance)" {
    const relu = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64 });
    const sig = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .act = .sigmoid });
    try std.testing.expect(sig.value < 0.7 * relu.value);
}

test "Fourier features on few noisy rows over-learn: worse than raw inputs (matrix: 1.13 against 0.163)" {
    const raw = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64 });
    const four = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .fourier = 6 });
    try std.testing.expect(four.value > 2 * raw.value);
}

test "blocks: one 3x3 block learns Life on 8x8 boards exactly, and the same weights play it on 32x32" {
    const a = std.heap.smp_allocator;
    var set = try ch.make(a, .{ .kind = .life, .level = 8 });
    defer set.deinit(a);
    const pool = try zn.cpu.Pool.init(a, 0);
    defer pool.deinit();
    var tr = try set.train(a, std.testing.io, .{ .layers = &.{}, .blocks = &.{16}, .steps = 2000, .batch = 64 }, .{ .pool = pool });
    defer tr.deinit(a);
    const sc = try ch.score(a, &set, &tr);
    std.debug.print("  life 8 (one block, {d} knobs): cells {d:.4}, boards {d:.4}\n", .{ tr.spec.paramCount(), sc.value, sc.whole });
    try std.testing.expect(sc.whole == 1);
    var big = try ch.make(a, .{ .kind = .life, .level = 32, .rows = 1, .test_rows = 500 });
    defer big.deinit(a);
    var moved = try tr.regrid(a, big.grid.?);
    defer moved.deinit(a);
    const sb = try ch.score(a, &big, &moved);
    std.debug.print("  life 32 with the 8x8 weights: cells {d:.4}, boards {d:.4}\n", .{ sb.value, sb.whole });
    try std.testing.expect(sb.whole == 1);
}

test "patch shape from the data: a 5x5 block trained on the plus rule leans on exactly the plus" {
    const a = std.heap.smp_allocator;
    var set = try ch.make(a, .{ .kind = .rule, .level = 1 });
    defer set.deinit(a);
    const pool = try zn.cpu.Pool.init(a, 0);
    defer pool.deinit();
    var tr = try set.train(a, std.testing.io, .{ .layers = &.{}, .blocks = &.{16}, .block_k = 5, .steps = 3000, .batch = 64 }, .{ .pool = pool });
    defer tr.deinit(a);
    const sc = try ch.score(a, &set, &tr);
    const map = try zn.conv.weightMap(a, tr.spec, tr.params, 0);
    defer a.free(map);
    const mask = zn.conv.maskFrom(map, 0.3);
    std.debug.print("  rule plus, 5x5 block: boards {d:.4}; mask read off {x}\n", .{ sc.whole, mask });
    try std.testing.expect(sc.whole == 1);
    // The reach-1 plus inside the 5x5 window: centre (2,2) and (1,2), (2,1), (2,3), (3,2).
    var want: u64 = 0;
    for ([_]usize{ 7, 11, 12, 13, 17 }) |p| want |= @as(u64, 1) << @intCast(p);
    try std.testing.expectEqual(want, mask);
}

test "known limit: from raw coordinates the 4-winding galaxy stays above 0.25 of the variance (measured 0.34 at patience 50, 0.42-0.61 at 20)" {
    const sc = try run(.{ .kind = .galaxy, .level = 8 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} } });
    try std.testing.expect(sc.value > 0.25);
}
