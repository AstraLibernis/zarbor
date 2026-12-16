// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The capability gate: `zig build capability` (always ReleaseFast).
//! Unit tests check that the code computes what it says; these check what
//! zneuro can DO, by training real problems with known answers
//! (src/challenges/challenges.zig) through the one training path (src/engine/recipe.zig).
//! Each check is a lesson measured in plans/zarbor/archive/neurons-PLAN-2026-11-30.md, with its threshold a
//! margin below the measured value. A change that makes zneuro worse at
//! something it learned to do fails here.
//!
//! 14 checks (counted 2026-12-16): 12 abilities and lessons below, and 2 named "known limit"
//! (a 16x16 maze and the 4-winding galaxy from raw coordinates). Keep the count in
//! neurons/README.md the same when one is added or removed.
//!
//! "Known limit" checks assert what zneuro can NOT yet do. When one fails
//! because the library got better, that is news: measure it, write it in
//! plans/zarbor/archive/neurons-PLAN-2026-11-30.md, and move the limit.
//!
//! Every run is deterministic (fixed seeds; the CPU backend gives the same
//! bits at any thread count), so a threshold never flickers.
//!
//! A passing gate prints nothing (the build runner reports any output as a
//! failed command); a failing check prints what it measured against what it
//! needed. `zig-out/bin/allchallenges` shows every score.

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
    return ch.score(a, &set, &tr);
}

/// Passes silently; on failure prints what was measured, then fails.
fn need(ok: bool, comptime what: []const u8, args: anytype) !void {
    if (ok) return;
    std.debug.print("capability lost: " ++ what ++ "\n", args);
    return error.CapabilityLost;
}

test "spirals with 8 arms: at least 99% right with a small network (measured 99.65%)" {
    const sc = try run(.{ .kind = .spirals, .level = 8 }, .{ .steps = 30_000, .batch = 64 });
    try need(sc.value >= 0.99, "spirals 8: {d:.4} right, needs 0.99", .{sc.value});
}

test "patience: the default does not stop two spirals on a plateau (99.8% at 20, 91% at 3)" {
    const sc = try run(.{ .kind = .spirals, .level = 2, .rows = 2000 }, .{});
    try need(sc.value >= 0.99, "spirals 2 at default patience: {d:.4} right, needs 0.99", .{sc.value});
}

test "a 4x4 maze is redrawn exactly, every pixel" {
    const sc = try run(.{ .kind = .maze, .level = 4 }, .{ .steps = 30_000, .batch = 64 });
    try need(sc.redrawn, "maze 4: {d:.4} of pixels, needs all", .{sc.pixels});
}

test "Fourier features: a 16x16 maze at least 98.5% of pixels (measured 99.4-99.5%)" {
    const sc = try run(.{ .kind = .maze, .level = 16 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} }, .fourier = 6 });
    try need(sc.pixels >= 0.985, "maze 16 with Fourier: {d:.4} of pixels, needs 0.985", .{sc.pixels});
}

test "known limit: from raw coordinates a 16x16 maze stays below 80% of pixels (measured 69%)" {
    const sc = try run(.{ .kind = .maze, .level = 16 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} } });
    try need(sc.pixels < 0.80, "known limit moved (news): raw maze 16 at {d:.4} of pixels, limit was below 0.80", .{sc.pixels});
}

test "Fourier features: a galaxy winding 4 times within 0.12 of the variance (measured 0.038 at patience 50)" {
    const sc = try run(.{ .kind = .galaxy, .level = 8 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} }, .fourier = 6 });
    try need(sc.unexplained <= 0.12, "galaxy 8 with Fourier: error {d:.4} of the variance, needs 0.12 or less", .{sc.unexplained});
}

test "few noisy rows: a smooth bend (sigmoid) beats ReLU (matrix: 0.060 against 0.163 of the variance)" {
    const relu = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64 });
    const sig = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .act = .sigmoid });
    try need(sig.unexplained < 0.7 * relu.unexplained, "noisy 3: sigmoid {d:.4} against ReLU {d:.4}, needs under 0.7x", .{ sig.unexplained, relu.unexplained });
}

test "Fourier features on few noisy rows over-learn: worse than raw inputs (matrix: 1.13 against 0.163)" {
    const raw = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64 });
    const four = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .fourier = 6 });
    try need(four.unexplained > 2 * raw.unexplained, "noisy 3: Fourier {d:.4} against raw {d:.4}, expected over 2x", .{ four.unexplained, raw.unexplained });
}

test "sigmoid with weight decay 1 collapses on few noisy rows (all challenges: 0.65 against 0.06)" {
    const sig = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .act = .sigmoid });
    const both = try run(.{ .kind = .noisy, .level = 3 }, .{ .steps = 30_000, .batch = 64, .act = .sigmoid, .optimizer = .{ .weight_decay = 1 } });
    try need(both.unexplained > 4 * sig.unexplained, "known trap moved (news): sigmoid + decay 1 at {d:.4} against sigmoid {d:.4}", .{ both.unexplained, sig.unexplained });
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
    try need(sc.whole == 1, "life 8, one block: {d:.4} of boards, needs all", .{sc.whole});
    var big = try ch.make(a, .{ .kind = .life, .level = 32, .rows = 1, .test_rows = 500 });
    defer big.deinit(a);
    var moved = try tr.regrid(a, big.grid.?);
    defer moved.deinit(a);
    const sb = try ch.score(a, &big, &moved);
    try need(sb.whole == 1, "life 32 with the 8x8 weights: {d:.4} of boards, needs all", .{sb.whole});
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
    try need(sc.whole == 1, "rule plus, 5x5 block: {d:.4} of boards, needs all", .{sc.whole});
    // The reach-1 plus inside the 5x5 window: centre (2,2) and (1,2), (2,1), (2,3), (3,2).
    var want: u64 = 0;
    for ([_]usize{ 7, 11, 12, 13, 17 }) |p| want |= @as(u64, 1) << @intCast(p);
    try need(mask == want, "rule plus: mask read off {x}, the plus is {x}", .{ mask, want });
}

test "known limit: from raw coordinates the 4-winding galaxy stays above 0.25 of the variance (measured 0.34 at patience 50, 0.42-0.61 at 20)" {
    const sc = try run(.{ .kind = .galaxy, .level = 8 }, .{ .layers = deep, .steps = 30_000, .batch = 64, .schedule = .{ .cosine = .{} } });
    try need(sc.unexplained > 0.25, "known limit moved (news): raw galaxy 8 at {d:.4} of the variance, limit was above 0.25", .{sc.unexplained});
}

test "exact answers: brackets of length 12 judged right on every one of the 4,096 strings (trained on 3,000 draws)" {
    const sc = try run(.{ .kind = .brackets, .level = 12, .rows = 3000 }, .{ .steps = 30_000, .batch = 64 });
    try need(sc.whole == 1, "brackets 12: {d:.4} of all strings right, needs every one", .{sc.whole});
}

// The gates above that score every input include inputs training drew
// (brackets 12: all 132 balanced strings, so its unseen strings are one
// class only). This one is generalisation: parity 12 from 3,000 draws
// leaves 1,976 of the 4,096 inputs unseen, both classes.
test "generalises: tanh judges parity 12 right on the inputs it never trained on (measured 1.0000 of 1,976)" {
    const sc = try run(.{ .kind = .parity, .level = 12, .rows = 3000 }, .{ .act = .tanh, .lr = 0.01 });
    try need(sc.unseen_rows > 1000, "parity 12: only {d} unseen inputs", .{sc.unseen_rows});
    try need(sc.unseen >= 0.99, "parity 12 with tanh: {d:.4} right on the {d} unseen inputs, needs 0.99", .{ sc.unseen, sc.unseen_rows });
}
