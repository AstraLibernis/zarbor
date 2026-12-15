// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where a model is wrong (neurons/docs/archive/PLAN-2026-12-15.md "Where it is wrong"): a model's mistakes on rows it did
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
//! rows. How sure: `z`, from a one-way analysis of variance over the cells (the F test, as a
//! normal score). How useful: `explained`, the share of the spread cell-mates could account
//! for.
//!
//! Imports `std` and base `bins`: a base module (router.zig `base`), imported by name as `errors`.

const std = @import("std");
const bins_mod = @import("bins");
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
    var distinct: usize = 0;
    for (present.items, 0..) |v, i| distinct += @intFromBool(i == 0 or v != present.items[i - 1]);
    if (distinct <= bins) {
        for (present.items, 0..) |v, i| if (i > 0 and v != present.items[i - 1]) try edges.append(gpa, v);
    } else {
        // A cut at the smallest value would leave the first cell empty (a column of mostly
        // zeros, as spending is): cut only above it, and above the previous cut (base bins).
        try bins_mod.equalShareCuts(gpa, &edges, present.items, bins);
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

/// A named key: `COLUMN`, or `COLUMN/STOP` for the column's text cut before the first STOP
/// (`Name/,`: Titanic's surname). Used by the error map's `key=` and neurons' hubgroups.
pub const KeySpec = struct {
    name: []const u8,
    stop: ?u8 = null,

    /// Splits only: `error.BadKey` when a `/` is not followed by exactly one character. An
    /// empty column name is left to the caller (each part reports it its own way).
    pub fn parse(spec: []const u8) error{BadKey}!KeySpec {
        const slash = std.mem.findScalar(u8, spec, '/') orelse return .{ .name = spec };
        if (spec.len != slash + 2) return error.BadKey;
        return .{ .name = spec[0..slash], .stop = spec[slash + 1] };
    }
};

/// `text` cut before the first `stop`, when given and present.
pub fn cutAt(text: []const u8, stop: ?u8) []const u8 {
    if (stop) |s| if (std.mem.findScalar(u8, text, s)) |at| return text[0..at];
    return text;
}

/// An id per distinct text, in order of first appearance. The texts are copied, so one set of
/// ids can span several files (the same ticket in train and test is one group).
pub const TextIds = struct {
    map: std.array_hash_map.String(i32) = .empty,

    pub fn deinit(t: *TextIds, gpa: Allocator) void {
        for (t.map.keys()) |k| gpa.free(k);
        t.map.deinit(gpa);
    }

    /// The id of `text` (a new text takes the next one); -1 for empty text.
    pub fn id(t: *TextIds, gpa: Allocator, text: []const u8) Allocator.Error!i32 {
        if (text.len == 0) return -1;
        const e = try t.map.getOrPut(gpa, text);
        if (!e.found_existing) {
            // Own the key: `text` may be a buffer the caller overwrites.
            e.key_ptr.* = gpa.dupe(u8, text) catch |err| {
                _ = t.map.swapRemove(text);
                return err;
            };
            e.value_ptr.* = @intCast(t.map.count() - 1);
        }
        return e.value_ptr.*;
    }
};

/// A text column as keys: rows with the same text (cut before the first `stop`, if given) share
/// a cell; null or empty text: none.
pub fn textKeys(gpa: Allocator, texts: []const ?[]const u8, stop: ?u8) !Keys {
    var ids: TextIds = .{};
    defer ids.deinit(gpa);
    const cell = try gpa.alloc(i32, texts.len);
    errdefer gpa.free(cell);
    for (texts, cell) |t0, *c| c.* = try ids.id(gpa, cutAt(t0 orelse "", stop));
    return .{ .cell = cell, .cells = @intCast(ids.map.count()) };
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
    /// One-way analysis of variance over the cells (rows in no cell form one more cell): the F
    /// ratio of between-cell to within-cell spread and its degrees of freedom. F near 1: the
    /// cells differ no more than random groupings of the same sizes would.
    f: f64 = 0,
    df1: f64 = 0,
    df2: f64 = 0,
    /// Share of the measured values' spread a row's cell-mates could explain: over every row,
    /// the squared correlation between a row and the mean of its m - 1 cell-mates,
    /// (m - 1) r^2 / (1 + (m - 2) r) with r = `value` (0 when r <= 0 or a row is alone).
    /// Says how useful a weak spot is; z says only how sure it is.
    explained: f64 = 0,

    /// F as a standard normal score (Paulson's approximation of the F distribution): how many
    /// standard deviations above what random cells of these sizes give. 0 without pairs.
    pub fn z(m: Measure) f64 {
        if (m.pairs == 0 or m.df1 < 1 or m.df2 < 1) return 0;
        return paulson(m.f, m.df1, m.df2);
    }
};

/// An F(d1, d2) value as a standard normal score (Paulson 1942; Abramowitz and Stegun
/// 26.6.15): accurate to about 0.01 in z for d2 above a few, at any size of cells.
pub fn paulson(f: f64, d1: f64, d2: f64) f64 {
    const a = 2 / (9 * d1);
    const b = 2 / (9 * d2);
    const cr = std.math.cbrt(@max(f, 0));
    return ((1 - b) * cr - (1 - a)) / @sqrt(a + b * cr * cr);
}

/// Scratch for `measure`, for at most `max_cells` cells.
pub const Work = struct {
    sums: []f64,
    squares: []f64,
    counts: []u32,

    pub fn init(gpa: Allocator, max_cells: usize) !Work {
        const sums = try gpa.alloc(f64, max_cells);
        errdefer gpa.free(sums);
        const squares = try gpa.alloc(f64, max_cells);
        errdefer gpa.free(squares);
        return .{ .sums = sums, .squares = squares, .counts = try gpa.alloc(u32, max_cells) };
    }

    pub fn deinit(w: *Work, gpa: Allocator) void {
        gpa.free(w.sums);
        gpa.free(w.squares);
        gpa.free(w.counts);
        w.* = undefined;
    }
};

/// One measure of a grouping: how alike rows of one cell are (`value`, `explained`) and how
/// sure that is (`z`, from a one-way analysis of variance; the earlier random-grouping control
/// gave inflated z for groupings of few, very uneven cells, as 20 draws of a skewed statistic
/// estimate its spread badly).
pub fn measure(w: *Work, keys: Keys, c: []const f64, variance: f64) Measure {
    std.debug.assert(w.sums.len >= keys.cells);
    const real = together(w, keys, c, variance);
    const explained = explainedShare(w.counts[0..keys.cells], keys.cell.len, real.value);
    // Analysis of variance; rows in no cell are one more cell, so every row is counted.
    const n = keys.cell.len;
    var total: f64 = 0;
    var total_sq: f64 = 0;
    var miss_sum: f64 = 0;
    var miss_n: f64 = 0;
    for (keys.cell, c) |k, x| {
        total += x;
        total_sq += x * x;
        if (k < 0) {
            miss_sum += x;
            miss_n += 1;
        }
    }
    const nf: f64 = @floatFromInt(n);
    const grand = total / nf;
    var between: f64 = 0;
    var groups: f64 = 0;
    for (w.sums[0..keys.cells], w.counts[0..keys.cells]) |t, m_| if (m_ > 0) {
        const m: f64 = @floatFromInt(m_);
        between += m * (t / m - grand) * (t / m - grand);
        groups += 1;
    };
    if (miss_n > 0) {
        between += miss_n * (miss_sum / miss_n - grand) * (miss_sum / miss_n - grand);
        groups += 1;
    }
    const all = total_sq - nf * grand * grand;
    const within = @max(all - between, 0);
    var out: Measure = .{ .value = real.value, .pairs = real.pairs, .explained = explained };
    if (groups < 2 or nf - groups < 1) return out;
    out.df1 = groups - 1;
    out.df2 = nf - groups;
    out.f = if (within > 0) (between / out.df1) / (within / out.df2) else 1e12;
    return out;
}

/// `Measure.explained` for cells of `counts` rows out of `rows`, at correlation `r`.
pub fn explainedShare(counts: []const u32, rows: usize, r: f64) f64 {
    if (r <= 0 or rows == 0) return 0;
    var s: f64 = 0;
    for (counts) |m_| if (m_ >= 2) {
        const m: f64 = @floatFromInt(m_);
        s += m * @min(1, (m - 1) * r * r / (1 + (m - 2) * r));
    };
    return s / @as(f64, @floatFromInt(rows));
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
