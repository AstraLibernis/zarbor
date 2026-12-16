// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of the base module `errors` (src/base/errors.zig), reached by name (W3).

const std = @import("std");
const errors = @import("errors");
const Allocator = std.mem.Allocator;
const Keys = errors.Keys;
const levelKeys = errors.levelKeys;
const numberKeys = errors.numberKeys;
const KeySpec = errors.KeySpec;
const cutAt = errors.cutAt;
const TextIds = errors.TextIds;
const textKeys = errors.textKeys;
const pairKeys = errors.pairKeys;
const centred = errors.centred;
const together = errors.together;
const Work = errors.Work;
const measure = errors.measure;
const explainedShare = errors.explainedShare;
const cells = errors.cells;

const testing = std.testing;

test "together: a hand example, alike within cells, opposite within cells, no pairs" {
    const a = testing.allocator;
    var w = try Work.init(a, 2);
    defer w.deinit(a);
    var cell = [_]i32{ 0, 0, 1, 1 };
    const keys: Keys = .{ .cell = &cell, .cells = 2 };
    // Centred, variance 1: cells {1, 1} and {-1, -1}: each cell's two rows alike.
    const alike = together(&w, keys, &.{ 1, 1, -1, -1 }, 1);
    try testing.expectApproxEqAbs(1.0, alike.value, 1e-12);
    try testing.expectEqual(@as(u64, 2), alike.pairs);
    // {1, -1} and {1, -1}: each cell's rows opposite.
    try testing.expectApproxEqAbs(-1.0, together(&w, keys, &.{ 1, -1, 1, -1 }, 1).value, 1e-12);
    // Every row alone: no pairs, nothing measured.
    var alone = [_]i32{ 0, 1, -1, -1 };
    try testing.expectEqual(@as(u64, 0), together(&w, .{ .cell = &alone, .cells = 2 }, &.{ 1, 1, -1, -1 }, 1).pairs);
}

test "explainedShare: the formula on a hand example; nothing for r <= 0 or rows alone" {
    // Two cells of 4 rows out of 10 (two alone), r = 0.5: (3 * 0.25) / (1 + 2 * 0.5) = 0.375
    // for each of 8 rows; over 10 rows 0.3.
    try testing.expectApproxEqAbs(0.3, explainedShare(&.{ 4, 4, 1, 1 }, 10, 0.5), 1e-12);
    try testing.expectEqual(@as(f64, 0), explainedShare(&.{ 4, 4 }, 8, -0.2));
    try testing.expectEqual(@as(f64, 0), explainedShare(&.{ 1, 1, 1 }, 3, 0.9));
}

test "numberKeys: equal-count cells, few values one cell each, NaN in none" {
    const a = testing.allocator;
    const nan = std.math.nan(f32);
    var k = try numberKeys(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8, nan }, 4);
    defer k.deinit(a);
    try testing.expectEqual(@as(u32, 4), k.cells);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 1, 1, 2, 2, 3, 3, -1 }, k.cell);
    var few = try numberKeys(a, &.{ 3, 1, 3, 1, 2 }, 8);
    defer few.deinit(a);
    try testing.expectEqual(@as(u32, 3), few.cells);
    try testing.expectEqualSlices(i32, &.{ 2, 0, 2, 0, 1 }, few.cell);
    // Ties stay together: most rows 0, the cut cannot split them.
    var tied = try numberKeys(a, &.{ 0, 0, 0, 0, 0, 0, 5, 9, 12, 20 }, 4);
    defer tied.deinit(a);
    for (tied.cell[0..6]) |c| try testing.expectEqual(@as(i32, 0), c);
}

test "textKeys: same text one cell, cut at a stop, empty in none" {
    const a = testing.allocator;
    var k = try textKeys(a, &.{ "Ash, A", "Ash, B", "Birch, C", null, "", "Ash" }, ',');
    defer k.deinit(a);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 1, -1, -1, 0 }, k.cell);
    try testing.expectEqual(@as(u32, 2), k.cells);
}

test "KeySpec: a column, or a column cut at one character; the name left to the caller" {
    const plain = try KeySpec.parse("Ticket");
    try testing.expectEqualStrings("Ticket", plain.name);
    try testing.expectEqual(@as(?u8, null), plain.stop);
    const cut = try KeySpec.parse("Name/,");
    try testing.expectEqualStrings("Name", cut.name);
    try testing.expectEqual(@as(?u8, ','), cut.stop);
    try testing.expectError(error.BadKey, KeySpec.parse("Name/"));
    try testing.expectError(error.BadKey, KeySpec.parse("Name/,,"));
    // An empty name splits fine: the error map then finds no such column, hubgroups refuses it.
    try testing.expectEqualStrings("", (try KeySpec.parse("/,")).name);
    try testing.expectEqualStrings("", (try KeySpec.parse("")).name);
}

test "TextIds: ids in order of first appearance, kept across calls, from a reused buffer" {
    const a = testing.allocator;
    var ids: TextIds = .{};
    defer ids.deinit(a);
    var buf: [8]u8 = undefined;
    @memcpy(buf[0..3], "abc");
    try testing.expectEqual(@as(i32, 0), try ids.id(a, buf[0..3]));
    @memcpy(buf[0..3], "xyz"); // the first key must not change with the buffer
    try testing.expectEqual(@as(i32, 1), try ids.id(a, buf[0..3]));
    try testing.expectEqual(@as(i32, 0), try ids.id(a, "abc"));
    try testing.expectEqual(@as(i32, -1), try ids.id(a, ""));
    try testing.expectEqualStrings("ab", cutAt("ab,c", ','));
    try testing.expectEqualStrings("ab,c", cutAt("ab,c", null));
}

test "pairKeys and levelKeys: dense cells, a missing side gives none" {
    const a = testing.allocator;
    const nan = std.math.nan(f32);
    var x = try levelKeys(a, &.{ 7, 7, 9, nan, 9 });
    defer x.deinit(a);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 1, -1, 1 }, x.cell);
    var y = try levelKeys(a, &.{ 1, 2, 1, 1, 1 });
    defer y.deinit(a);
    var p = try pairKeys(a, x, y);
    defer p.deinit(a);
    try testing.expectEqual(@as(u32, 3), p.cells);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, -1, 2 }, p.cell);
}

/// Rows 0..n in cells of `size` (the last ones alone), dealt in a shuffled order.
fn randomCells(a: Allocator, n: usize, size: usize, r: std.Random) !Keys {
    const order = try a.alloc(u32, n);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    r.shuffle(u32, order);
    const cell = try a.alloc(i32, n);
    for (order, 0..) |row, i| cell[row] = @intCast(i / size);
    return .{ .cell = cell, .cells = @intCast((n + size - 1) / size) };
}

test "a weak spot planted in noise is found; random groupings stay inside the control" {
    const a = testing.allocator;
    const n = 4000;
    var prng: std.Random.DefaultPrng = .init(11);
    const r = prng.random();
    // Planted: groups of 4 share an offset of 0.5 on top of unit noise (correlation ~0.2).
    var planted = try randomCells(a, n, 4, r);
    defer planted.deinit(a);
    const offset = try a.alloc(f64, planted.cells);
    defer a.free(offset);
    for (offset) |*o| o.* = 0.5 * r.floatNorm(f64);
    const v = try a.alloc(f64, n);
    defer a.free(v);
    for (v, planted.cell) |*x, k| x.* = r.floatNorm(f64) + offset[@intCast(k)];
    const c = try centred(a, v);
    defer a.free(c.values);
    var w = try Work.init(a, n);
    defer w.deinit(a);
    const found = measure(&w, planted, c.values, c.variance);
    try testing.expect(found.z() > 6);
    try testing.expect(found.value > 0.1 and found.value < 0.35);
    // Correlation 0.2 in cells of 4: each row's three cell-mates explain 3(0.04)/1.4 = 8.6%.
    try testing.expect(found.explained > 0.04 and found.explained < 0.15);
    // Fifty unrelated groupings of sizes 2 to 50: none should look like a weak spot.
    var worst: f64 = 0;
    for (0..50) |i| {
        var other = try randomCells(a, n, 2 + i, r);
        defer other.deinit(a);
        worst = @max(worst, @abs(measure(&w, other, c.values, c.variance).z()));
    }
    try testing.expect(worst < 4.5);
}

test "few, very uneven cells: pure noise stays inside chance (the case 20 random draws got wrong)" {
    const a = testing.allocator;
    const n = 4000;
    var prng: std.Random.DefaultPrng = .init(5);
    const r = prng.random();
    // A yes/no column true for 3% of rows (like VIP), and a few rows with no value.
    const cell = try a.alloc(i32, n);
    defer a.free(cell);
    for (cell, 0..) |*k, i| k.* = if (i % 50 == 0) -1 else if (i % 33 == 0) 1 else 0;
    var w = try Work.init(a, 2);
    defer w.deinit(a);
    const v = try a.alloc(f64, n);
    defer a.free(v);
    var worst: f64 = 0;
    for (0..200) |_| {
        // Leftover-like values: skewed, not normal.
        for (v) |*x| x.* = if (r.float(f64) < 0.2) 0.8 else -0.2;
        const c = try centred(a, v);
        defer a.free(c.values);
        worst = @max(worst, @abs(measure(&w, .{ .cell = cell, .cells = 2 }, c.values, c.variance).z()));
    }
    // 200 tries: a normal score would rarely pass 3.5.
    try testing.expect(worst < 4.0);
    // And a real difference between the two cells is still seen.
    for (v, cell) |*x, k| x.* = (if (r.float(f64) < 0.2) @as(f64, 0.8) else -0.2) + (if (k == 1) @as(f64, 0.3) else 0);
    const c = try centred(a, v);
    defer a.free(c.values);
    try testing.expect(measure(&w, .{ .cell = cell, .cells = 2 }, c.values, c.variance).z() > 6);
}

test "cells: error rate and mean leftover per cell" {
    const a = testing.allocator;
    var cell = [_]i32{ 0, 0, 1, -1 };
    const got = try cells(a, .{ .cell = &cell, .cells = 2 }, &.{ 1, 0, 1, 1 }, &.{ 0.5, -0.1, 0.7, 0.9 });
    defer a.free(got);
    try testing.expectEqual(@as(u32, 2), got[0].rows);
    try testing.expectApproxEqAbs(0.5, got[0].wrong, 1e-12);
    try testing.expectApproxEqAbs(0.2, got[0].leftover, 1e-12);
    try testing.expectApproxEqAbs(1.0, got[1].wrong, 1e-12);
}
