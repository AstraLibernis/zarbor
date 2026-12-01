// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where a model is wrong (docs/PLAN.md "Where it is wrong"): a model's mistakes on rows it did
//! not train on, grouped. A grouping puts each row in a cell: one column's value (numbers in
//! equal-count bins), a pair of columns, or a named key such as a ticket. Two measures per
//! grouping, each against random groupings of the same cell sizes:
//!
//! - **bunching**: do the wrong answers gather in some cells? (the error heatmap's question:
//!   the error rate varies from cell to cell). Measured on `wrong - mean(wrong)`.
//! - **moving together**: inside a cell, are the leftovers (answer minus the model's chance) on
//!   the same side? (a hub's question: ticket-mates the model gets wrong the same way).
//!
//! Both are one number: the correlation between two different rows of the same cell,
//! `sum over cells (T^2 - Q) / pairs / variance`, with T the cell's sum and Q its sum of
//! squares of the centred values. 0 means rows in one cell are no more alike than any two
//! rows; random groupings of the same sizes give the control, and `z` says how many control
//! spreads the grouping sits above it.
//!
//! Only `std` is imported, so zarbor can import this file by path.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// A grouping: each row's cell, 0..cells-1, or -1 for a row in no cell (a missing value).
pub const Keys = struct {
    cell: []i32,
    cells: u32,

    pub fn deinit(k: *Keys, gpa: Allocator) void {
        gpa.free(k.cell);
        k.* = undefined;
    }
};

/// A text (or any whole-number coded) column: each distinct value its own cell; NaN none.
pub fn levelKeys(gpa: Allocator, values: []const f32) !Keys {
    var ids: std.AutoHashMapUnmanaged(u32, i32) = .empty;
    defer ids.deinit(gpa);
    const cell = try gpa.alloc(i32, values.len);
    errdefer gpa.free(cell);
    for (values, cell) |v, *c| {
        if (std.math.isNan(v)) {
            c.* = -1;
            continue;
        }
        const e = try ids.getOrPut(gpa, @bitCast(v));
        if (!e.found_existing) e.value_ptr.* = @intCast(ids.count() - 1);
        c.* = e.value_ptr.*;
    }
    return .{ .cell = cell, .cells = ids.count() };
}

/// A number column in at most `bins` equal-count cells (cut where the sorted present values
/// are; ties stay together, so a column with few values gets one cell per value). NaN: none.
pub fn numberKeys(gpa: Allocator, values: []const f32, bins: u32) !Keys {
    std.debug.assert(bins >= 1);
    var present: std.ArrayList(f32) = .empty;
    defer present.deinit(gpa);
    for (values) |v| if (!std.math.isNan(v)) try present.append(gpa, v);
    std.mem.sort(f32, present.items, {}, std.sort.asc(f32));
    // Edges: the distinct values at each 1/bins of the sorted list; a row's cell is how many
    // edges are at or below its value.
    var edges: std.ArrayList(f32) = .empty;
    defer edges.deinit(gpa);
    const n = present.items.len;
    var distinct: usize = 0;
    for (present.items, 0..) |v, i| distinct += @intFromBool(i == 0 or v != present.items[i - 1]);
    if (distinct <= bins) {
        for (present.items, 0..) |v, i| if (i > 0 and v != present.items[i - 1]) try edges.append(gpa, v);
    } else for (1..bins) |b| {
        // A cut at the smallest value would leave the first cell empty (a column of mostly
        // zeros, as spending is): cut only above it, and above the previous cut.
        const e = present.items[b * n / bins];
        const last = if (edges.items.len == 0) present.items[0] else edges.items[edges.items.len - 1];
        if (e > last) try edges.append(gpa, e);
    }
    const cell = try gpa.alloc(i32, values.len);
    for (values, cell) |v, *c| {
        c.* = if (std.math.isNan(v)) -1 else @intCast(std.sort.upperBound(f32, edges.items, v, orderF32));
    }
    return .{ .cell = cell, .cells = @intCast(edges.items.len + 1) };
}

fn orderF32(a: f32, b: f32) std.math.Order {
    return std.math.order(a, b);
}

/// A text column as keys: rows with the same text (cut before the first `stop`, if given) share
/// a cell; null or empty text: none.
pub fn textKeys(gpa: Allocator, texts: []const ?[]const u8, stop: ?u8) !Keys {
    var ids: std.array_hash_map.String(i32) = .empty;
    defer ids.deinit(gpa);
    const cell = try gpa.alloc(i32, texts.len);
    errdefer gpa.free(cell);
    for (texts, cell) |t0, *c| {
        var t = t0 orelse "";
        if (stop) |s| if (std.mem.findScalar(u8, t, s)) |at| {
            t = t[0..at];
        };
        if (t.len == 0) {
            c.* = -1;
            continue;
        }
        // The map borrows `t`: the caller's texts outlive this call.
        const e = try ids.getOrPut(gpa, t);
        if (!e.found_existing) e.value_ptr.* = @intCast(ids.count() - 1);
        c.* = e.value_ptr.*;
    }
    return .{ .cell = cell, .cells = @intCast(ids.count()) };
}

/// Two groupings crossed: a row's cell is its pair of cells (only pairs that occur get a cell);
/// a row in no cell of either is in none.
pub fn pairKeys(gpa: Allocator, a: Keys, b: Keys) !Keys {
    std.debug.assert(a.cell.len == b.cell.len);
    var ids: std.AutoHashMapUnmanaged(u64, i32) = .empty;
    defer ids.deinit(gpa);
    const cell = try gpa.alloc(i32, a.cell.len);
    errdefer gpa.free(cell);
    for (a.cell, b.cell, cell) |x, y, *c| {
        if (x < 0 or y < 0) {
            c.* = -1;
            continue;
        }
        const e = try ids.getOrPut(gpa, @as(u64, @intCast(x)) << 32 | @as(u64, @intCast(y)));
        if (!e.found_existing) e.value_ptr.* = @intCast(ids.count() - 1);
        c.* = e.value_ptr.*;
    }
    return .{ .cell = cell, .cells = ids.count() };
}

/// `v` centred on its mean over every row, and the variance of the result (1 if constant).
pub fn centred(gpa: Allocator, v: []const f64) !struct { values: []f64, variance: f64 } {
    const out = try gpa.alloc(f64, v.len);
    var mean: f64 = 0;
    for (v) |x| mean += x / @as(f64, @floatFromInt(v.len));
    var sq: f64 = 0;
    for (v, out) |x, *o| {
        o.* = x - mean;
        sq += o.* * o.*;
    }
    const variance = sq / @as(f64, @floatFromInt(v.len));
    return .{ .values = out, .variance = if (variance > 0) variance else 1 };
}

/// The correlation between two different rows of one cell, for centred values `c` with
/// `variance`. `pairs`: how many such pairs of rows there are. Uses `w`'s per-cell sums.
pub fn together(w: *Work, keys: Keys, c: []const f64, variance: f64) struct { value: f64, pairs: u64 } {
    const sums = w.sums[0..keys.cells];
    const squares = w.squares[0..keys.cells];
    const counts = w.counts[0..keys.cells];
    @memset(sums, 0);
    @memset(squares, 0);
    @memset(counts, 0);
    for (keys.cell, c) |k, x| if (k >= 0) {
        const i: usize = @intCast(k);
        sums[i] += x;
        squares[i] += x * x;
        counts[i] += 1;
    };
    var s: f64 = 0;
    var pairs: u64 = 0;
    for (sums, squares, counts) |t, q, m| {
        s += t * t - q;
        pairs += @as(u64, m) * (m -| 1);
    }
    if (pairs == 0) return .{ .value = 0, .pairs = 0 };
    return .{ .value = s / @as(f64, @floatFromInt(pairs)) / variance, .pairs = pairs / 2 };
}

pub const Measure = struct {
    value: f64,
    pairs: u64,
    control_mean: f64,
    control_sd: f64,

    /// How many control spreads above the control's mean (0 when there are no pairs).
    pub fn z(m: Measure) f64 {
        if (m.pairs == 0) return 0;
        return (m.value - m.control_mean) / @max(m.control_sd, 1e-12);
    }
};

/// Scratch for `measure`, sized for `rows` rows and at most `max_cells` cells.
pub const Work = struct {
    sums: []f64,
    squares: []f64,
    counts: []u32,
    /// The real grouping's cell sizes, kept while the controls reuse `counts`.
    sizes: []u32,
    order: []u32,
    shuffled: []i32,

    pub fn init(gpa: Allocator, rows: usize, max_cells: usize) !Work {
        const sums = try gpa.alloc(f64, max_cells);
        errdefer gpa.free(sums);
        const squares = try gpa.alloc(f64, max_cells);
        errdefer gpa.free(squares);
        const counts = try gpa.alloc(u32, max_cells);
        errdefer gpa.free(counts);
        const sizes = try gpa.alloc(u32, max_cells);
        errdefer gpa.free(sizes);
        const order = try gpa.alloc(u32, rows);
        errdefer gpa.free(order);
        return .{ .sums = sums, .squares = squares, .counts = counts, .sizes = sizes, .order = order, .shuffled = try gpa.alloc(i32, rows) };
    }

    pub fn deinit(w: *Work, gpa: Allocator) void {
        gpa.free(w.sums);
        gpa.free(w.squares);
        gpa.free(w.counts);
        gpa.free(w.sizes);
        gpa.free(w.order);
        gpa.free(w.shuffled);
        w.* = undefined;
    }
};

/// One measure of a grouping, with `draws` random groupings of the same cell sizes as the
/// control (rows dealt at random into cells of those sizes; the rest in no cell). Seeded:
/// the same call gives the same answer.
pub fn measure(w: *Work, keys: Keys, c: []const f64, variance: f64, draws: u32, seed: u64) Measure {
    std.debug.assert(w.sums.len >= keys.cells and w.order.len >= keys.cell.len);
    const real = together(w, keys, c, variance);
    if (real.pairs == 0 or draws < 2) return .{ .value = real.value, .pairs = real.pairs, .control_mean = 0, .control_sd = 0 };
    // Cell sizes, laid out as runs of the shuffled rows.
    const n = keys.cell.len;
    const sizes = w.sizes[0..keys.cells];
    @memcpy(sizes, w.counts[0..keys.cells]);
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var mean: f64 = 0;
    var sq: f64 = 0;
    for (0..draws) |_| {
        for (w.order[0..n], 0..) |*o, i| o.* = @intCast(i);
        r.shuffle(u32, w.order[0..n]);
        @memset(w.shuffled[0..n], -1);
        var at: usize = 0;
        for (sizes, 0..) |size, cell| {
            for (w.order[at..][0..size]) |row| w.shuffled[row] = @intCast(cell);
            at += size;
        }
        const ctrl = together(w, .{ .cell = w.shuffled[0..n], .cells = keys.cells }, c, variance);
        mean += ctrl.value;
        sq += ctrl.value * ctrl.value;
    }
    const d: f64 = @floatFromInt(draws);
    mean /= d;
    const sd = @sqrt(@max(0, (sq - d * mean * mean) / (d - 1)));
    return .{ .value = real.value, .pairs = real.pairs, .control_mean = mean, .control_sd = sd };
}

/// One cell of a grouping, for a heatmap: its rows, their error rate and mean leftover.
pub const Cell = struct { rows: u32 = 0, wrong: f64 = 0, leftover: f64 = 0 };

/// Every cell's rows, error rate (`wrong` is 1 for a wrong answer, else 0) and mean leftover.
pub fn cells(gpa: Allocator, keys: Keys, wrong: []const f64, leftover: []const f64) ![]Cell {
    const out = try gpa.alloc(Cell, keys.cells);
    @memset(out, .{});
    for (keys.cell, wrong, leftover) |k, x, l| if (k >= 0) {
        const c = &out[@intCast(k)];
        c.rows += 1;
        c.wrong += x;
        c.leftover += l;
    };
    for (out) |*c| if (c.rows > 0) {
        const m: f64 = @floatFromInt(c.rows);
        c.wrong /= m;
        c.leftover /= m;
    };
    return out;
}

// ---- tests -----------------------------------------------------------------

const testing = std.testing;

test "together: a hand example, alike within cells, opposite within cells, no pairs" {
    const a = testing.allocator;
    var w = try Work.init(a, 4, 2);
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
    var w = try Work.init(a, n, n);
    defer w.deinit(a);
    const found = measure(&w, planted, c.values, c.variance, 20, 1);
    try testing.expect(found.z() > 6);
    try testing.expect(found.value > 0.1 and found.value < 0.35);
    // Fifty unrelated groupings of sizes 2 to 50: none should look like a weak spot.
    var worst: f64 = 0;
    for (0..50) |i| {
        var other = try randomCells(a, n, 2 + i, r);
        defer other.deinit(a);
        worst = @max(worst, @abs(measure(&w, other, c.values, c.variance, 20, 100 + i).z()));
    }
    try testing.expect(worst < 4.5);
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
