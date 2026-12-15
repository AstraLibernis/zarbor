// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Preparing training data: the same few methods whatever the data is.
//!
//! - `shuffle`: training takes batches in storage order, so rows stored by
//!   class or by source must be mixed first (zweave: spiral points stored
//!   arm by arm stalled most runs near 60% until shuffled).
//! - `split`: keep the last part back to measure on (early stopping).
//! - `augment`: add each row again in every equivalent form given as index
//!   maps (zweave: a board's 8 rotations and mirror images beat the
//!   baseline loop).
//! - `Replay`: a window of the last N rounds of data for a loop that makes
//!   its own data (zweave: 10 rounds beat 5 and beat "all rounds").
//!
//! Rows are `xw` inputs and `yw` targets wide, row after row.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Shuffles `rows` rows of x and y together, in place (Fisher-Yates).
pub fn shuffle(r: std.Random, x: []f32, y: []f32, xw: usize, yw: usize, rows: usize) void {
    std.debug.assert(x.len >= rows * xw and y.len >= rows * yw);
    var i = rows;
    while (i > 1) {
        i -= 1;
        const j = r.uintLessThan(usize, i + 1);
        for (0..xw) |k| std.mem.swap(f32, &x[i * xw + k], &x[j * xw + k]);
        for (0..yw) |k| std.mem.swap(f32, &y[i * yw + k], &y[j * yw + k]);
    }
}

/// The row order `shuffle` makes from the same generator state: after both, row i of the
/// shuffled data is row `order[i]` of the original. `order` starts as 0, 1, 2, ...
pub fn shuffleIndex(r: std.Random, order: []u32) void {
    var i = order.len;
    while (i > 1) {
        i -= 1;
        const j = r.uintLessThan(usize, i + 1);
        std.mem.swap(u32, &order[i], &order[j]);
    }
}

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

pub const Split = struct {
    train_x: []const f32,
    train_y: []const f32,
    train_rows: usize,
    held_x: []const f32,
    held_y: []const f32,
    held_rows: usize,
};

/// The first rows for training, the last `fraction` (0 to <1) held back.
/// No copies: both parts are slices of x and y. Shuffle first.
pub fn split(x: []const f32, y: []const f32, xw: usize, yw: usize, rows: usize, fraction: f32) Split {
    std.debug.assert(fraction >= 0 and fraction < 1);
    const held: usize = @trunc(@as(f32, @floatFromInt(rows)) * fraction);
    const n = rows - held;
    return .{
        .train_x = x[0 .. n * xw],
        .train_y = y[0 .. n * yw],
        .train_rows = n,
        .held_x = x[n * xw .. rows * xw],
        .held_y = y[n * yw .. rows * yw],
        .held_rows = held,
    };
}

/// One equivalent form of a row: new input k is old input `in[k]`; new
/// target k is old target `out[k]` (null: targets unchanged).
pub const Map = struct {
    in: []const u32,
    out: ?[]const u32 = null,
};

pub const Rows = struct {
    x: []f32,
    y: []f32,
    rows: usize,

    pub fn deinit(d: *Rows, gpa: Allocator) void {
        gpa.free(d.x);
        gpa.free(d.y);
        d.* = undefined;
    }
};

/// The rows followed by one copy per map, rewritten by that map: `rows *
/// (1 + maps.len)` rows. Caller owns the result.
pub fn augment(gpa: Allocator, x: []const f32, y: []const f32, xw: usize, yw: usize, rows: usize, maps: []const Map) Allocator.Error!Rows {
    for (maps) |m| {
        std.debug.assert(m.in.len == xw);
        if (m.out) |o| std.debug.assert(o.len == yw);
    }
    const total = rows * (1 + maps.len);
    const ox = try gpa.alloc(f32, total * xw);
    errdefer gpa.free(ox);
    const oy = try gpa.alloc(f32, total * yw);
    @memcpy(ox[0 .. rows * xw], x[0 .. rows * xw]);
    @memcpy(oy[0 .. rows * yw], y[0 .. rows * yw]);
    for (maps, 1..) |m, c| for (0..rows) |r| {
        const dst = c * rows + r;
        for (m.in, 0..) |src, k| ox[dst * xw + k] = x[r * xw + src];
        if (m.out) |o| {
            for (o, 0..) |src, k| oy[dst * yw + k] = y[r * yw + src];
        } else @memcpy(oy[dst * yw ..][0..yw], y[r * yw ..][0..yw]);
    };
    return .{ .x = ox, .y = oy, .rows = total };
}

/// The last `window` rounds of data. Each round is copied in and owned;
/// the oldest is freed when a new one pushes it out.
pub const Replay = struct {
    window: usize,
    xw: usize,
    yw: usize,
    rounds: std.ArrayList(Rows) = .empty,

    pub fn init(window: usize, xw: usize, yw: usize) Replay {
        std.debug.assert(window > 0);
        return .{ .window = window, .xw = xw, .yw = yw };
    }

    pub fn deinit(rp: *Replay, gpa: Allocator) void {
        for (rp.rounds.items) |*d| d.deinit(gpa);
        rp.rounds.deinit(gpa);
        rp.* = undefined;
    }

    pub fn add(rp: *Replay, gpa: Allocator, x: []const f32, y: []const f32, rows: usize) Allocator.Error!void {
        var d: Rows = .{ .x = try gpa.dupe(f32, x[0 .. rows * rp.xw]), .y = undefined, .rows = rows };
        errdefer gpa.free(d.x);
        d.y = try gpa.dupe(f32, y[0 .. rows * rp.yw]);
        errdefer gpa.free(d.y);
        try rp.rounds.append(gpa, d);
        if (rp.rounds.items.len > rp.window) {
            var old = rp.rounds.orderedRemove(0);
            old.deinit(gpa);
        }
    }

    /// Rows kept, all rounds together.
    pub fn count(rp: *const Replay) usize {
        var n: usize = 0;
        for (rp.rounds.items) |d| n += d.rows;
        return n;
    }

    /// All kept rounds back to back, oldest first. Caller owns the result.
    pub fn assemble(rp: *const Replay, gpa: Allocator) Allocator.Error!Rows {
        const n = rp.count();
        const x = try gpa.alloc(f32, n * rp.xw);
        errdefer gpa.free(x);
        const y = try gpa.alloc(f32, n * rp.yw);
        var at: usize = 0;
        for (rp.rounds.items) |d| {
            @memcpy(x[at * rp.xw ..][0 .. d.rows * rp.xw], d.x);
            @memcpy(y[at * rp.yw ..][0 .. d.rows * rp.yw], d.y);
            at += d.rows;
        }
        return .{ .x = x, .y = y, .rows = n };
    }
};

/// How raw input columns become the network's inputs, kept with a model so
/// predictions see the same thing. With `fourier` = F > 0 each column is
/// scaled to [-1, 1] by the training rows' range (u), then followed by
/// sin(π·2^f·u) and cos(π·2^f·u) for f = 0..F-1.
///
/// Measured (docs/archive/PLAN-2026-11-30.md, harder pictures): from raw (x, y) a network
/// learns smooth shapes but stops at fine detail (a 16-cell maze 69% of
/// pixels right, whatever its size); with 6 bands, 99.4%.
pub const Encoding = struct {
    /// Raw columns in.
    raw: u32,
    /// Frequency bands per column; 0 passes the columns through unchanged.
    fourier: u32 = 0,
    /// Per raw column, the training rows' least and greatest value (owned;
    /// empty when fourier is 0).
    lo: []f32 = &.{},
    hi: []f32 = &.{},

    pub const max_fourier = 16;

    pub fn identity(raw: u32) Encoding {
        return .{ .raw = raw };
    }

    /// Network inputs per row.
    pub fn width(e: Encoding) u32 {
        return e.raw * (1 + 2 * e.fourier);
    }

    /// Measures the ranges on `rows` rows of x (`raw` wide). Caller deinits.
    pub fn fit(gpa: Allocator, raw: u32, fourier: u32, x: []const f32, rows: usize) (Allocator.Error || error{TooManyBands})!Encoding {
        if (fourier > max_fourier) return error.TooManyBands;
        if (fourier == 0) return identity(raw);
        const lo = try gpa.alloc(f32, raw);
        errdefer gpa.free(lo);
        const hi = try gpa.alloc(f32, raw);
        @memset(lo, std.math.inf(f32));
        @memset(hi, -std.math.inf(f32));
        for (0..rows) |r| for (x[r * raw ..][0..raw], lo, hi) |v, *l, *h| {
            l.* = @min(l.*, v);
            h.* = @max(h.*, v);
        };
        if (rows == 0) {
            @memset(lo, 0);
            @memset(hi, 0);
        }
        return .{ .raw = raw, .fourier = fourier, .lo = lo, .hi = hi };
    }

    pub fn deinit(e: *Encoding, gpa: Allocator) void {
        gpa.free(e.lo);
        gpa.free(e.hi);
        e.* = undefined;
    }

    /// One row: `in` is `raw` wide, `out` is `width()` wide.
    pub fn apply(e: Encoding, in: []const f32, out: []f32) void {
        std.debug.assert(in.len == e.raw and out.len == e.width());
        if (e.fourier == 0) {
            @memcpy(out, in);
            return;
        }
        const per = 1 + 2 * e.fourier;
        for (in, 0..) |v, c| {
            const span = e.hi[c] - e.lo[c];
            // A constant column carries nothing: it becomes 0.
            const u = if (span > 0) 2 * (v - e.lo[c]) / span - 1 else 0;
            const o = out[c * per ..][0..per];
            o[0] = u;
            var freq: f32 = std.math.pi;
            for (0..e.fourier) |f| {
                o[1 + 2 * f] = @sin(freq * u);
                o[2 + 2 * f] = @cos(freq * u);
                freq *= 2;
            }
        }
    }

    /// Every row of x, encoded. Caller frees.
    pub fn applyAll(e: Encoding, gpa: Allocator, x: []const f32, rows: usize) Allocator.Error![]f32 {
        const w = e.width();
        const out = try gpa.alloc(f32, rows * w);
        for (0..rows) |r| e.apply(x[r * e.raw ..][0..e.raw], out[r * w ..][0..w]);
        return out;
    }
};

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
