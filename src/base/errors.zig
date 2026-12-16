// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where a model is wrong (plans/zarbor/archive/neurons-PLAN-2026-12-15.md "Where it is wrong"): a model's mistakes on rows it did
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
