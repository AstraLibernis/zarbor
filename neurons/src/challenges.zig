// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Problems with known answers, each a ladder from easy to hard, each with
//! an exact score. They test how zneuro is made: a change to the library
//! is judged by what it does to these numbers (the capability gate,
//! src/capability.zig), and a new kind of data is first tried here.
//!
//! - spirals, level = arms (three turns each): which arm is a point on.
//!   Score: share of test points right.
//! - maze, level = cells per side: a perfect maze drawn as (2·level + 1)²
//!   pixels; wall or open at a point. Score: share right; also the share of
//!   pixel centres right and whether every one is (the maze redrawn).
//! - galaxy, level = windings × 2: brightness of a bulge plus two
//!   log-spiral arms. Score: error as a share of the variance (0 is
//!   perfect, 1 is knowing only the mean).
//! - noisy, level = training rows / 100: y = sin(2·x0)·x1 + x2² over 5
//!   inputs (2 unused), noise sd 0.3 on the training rows only. Score:
//!   error against the true function, as a share of its variance. Tests
//!   over-learning.
//! - smooth, level = training rows / 1000: y = x0·x1 + sin(π·x2)·x3, clean.
//!   Score: error share. Tests how finely training settles.
//!
//! Inputs are in [-1, 1]: two coordinates for the pictures, 5 or 4 for the
//! regressions.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const recipe = @import("recipe.zig");

pub const Kind = enum {
    spirals,
    maze,
    galaxy,
    noisy,
    smooth,

    /// Classification (share right, higher is better) or regression (error
    /// share, lower is better).
    pub fn classifies(k: Kind) bool {
        return k == .spirals or k == .maze;
    }

    pub fn inputs(k: Kind) u32 {
        return switch (k) {
            .spirals, .maze, .galaxy => 2,
            .noisy => 5,
            .smooth => 4,
        };
    }
};

pub const Challenge = struct {
    kind: Kind,
    level: u32,
    /// Training and test rows.
    rows: usize = 20_000,
    test_rows: usize = 5000,
    /// The data's seed (the picture itself: the maze, the points).
    seed: u64 = 1,
};

pub const Set = struct {
    challenge: Challenge,
    /// `inputs` wide, `outputs` targets, row after row.
    inputs: u32,
    x: []f32,
    y: []f32,
    tx: []f32,
    ty: []f32,
    outputs: u32,
    group: [1]spec_mod.Group,
    /// maze only: walls[py * px + px_], side px.
    walls: []bool = &.{},
    px: u32 = 0,

    pub fn deinit(s: *Set, gpa: Allocator) void {
        for ([_][]f32{ s.x, s.y, s.tx, s.ty }) |b| gpa.free(b);
        gpa.free(s.walls);
        s.* = undefined;
    }

    /// The loss to train with. Points into the set: keep it alive.
    pub fn loss(s: *const Set) spec_mod.Loss {
        return if (s.challenge.kind.classifies()) .{ .softmax_groups = &s.group } else .mse;
    }

    /// Trains on the set's training rows. The result's loss points into
    /// the set: keep the set alive while using it. Caller deinits.
    pub fn train(s: *const Set, gpa: Allocator, io: std.Io, r: recipe.Recipe, where: recipe.Where) !recipe.Trained {
        return recipe.train(gpa, io, r, s.loss(), s.x, s.y, s.inputs, s.outputs, s.challenge.rows, where);
    }
};

pub const Score = struct {
    /// Share right (spirals, maze), or error share (galaxy).
    value: f64,
    /// maze: share of pixel centres right, and whether all are.
    pixels: f64 = std.math.nan(f64),
    redrawn: bool = false,

    pub fn higherIsBetter(kind: Kind) bool {
        return kind.classifies();
    }
};

pub fn validate(c: Challenge) error{BadLevel}!void {
    const ok = switch (c.kind) {
        .spirals => c.level >= 2 and c.level <= 64,
        .maze => c.level >= 1 and c.level <= 256,
        .galaxy => c.level >= 1 and c.level <= 64,
        .noisy, .smooth => c.level >= 1 and c.level <= 1000,
    };
    if (!ok or c.rows == 0 or c.test_rows == 0) return error.BadLevel;
}

/// The training and test rows of a challenge. Caller deinits.
/// The training and test rows of a challenge. For noisy and smooth the
/// level sets the training rows (`c.rows` is ignored). Caller deinits.
pub fn make(gpa: Allocator, c_in: Challenge) !Set {
    var c = c_in;
    switch (c.kind) {
        .noisy => c.rows = 100 * @as(usize, c.level),
        .smooth => c.rows = 1000 * @as(usize, c.level),
        else => {},
    }
    try validate(c);
    var prng: std.Random.DefaultPrng = .init(c.seed);
    const r = prng.random();
    const outs: u32 = switch (c.kind) {
        .spirals => c.level,
        .maze => 2,
        .galaxy, .noisy, .smooth => 1,
    };
    const xin = c.kind.inputs();
    const x = try gpa.alloc(f32, c.rows * xin);
    errdefer gpa.free(x);
    const y = try gpa.alloc(f32, c.rows * outs);
    errdefer gpa.free(y);
    const tx = try gpa.alloc(f32, c.test_rows * xin);
    errdefer gpa.free(tx);
    const ty = try gpa.alloc(f32, c.test_rows * outs);
    errdefer gpa.free(ty);
    var s: Set = .{ .challenge = c, .inputs = xin, .x = x, .y = y, .tx = tx, .ty = ty, .outputs = outs, .group = .{.{ .start = 0, .len = outs }} };
    if (c.kind == .maze) {
        s.walls = try makeMaze(gpa, c.level, c.seed);
        s.px = 2 * c.level + 1;
    }
    for ([_]bool{ false, true }) |is_test| {
        const n: usize = if (is_test) c.test_rows else c.rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        for (0..n) |i| {
            const xr = xs[i * xin ..][0..xin];
            const yr = ys[i * outs ..][0..outs];
            switch (c.kind) {
                .spirals => spiralPoint(r, c.level, xr, yr),
                .maze => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    const wall = isWall(s.walls, s.px, xr);
                    yr[0] = if (wall) 1 else 0;
                    yr[1] = if (wall) 0 else 1;
                },
                .galaxy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = galaxy(@as(f32, @floatFromInt(c.level)) / 2, xr);
                },
                .noisy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = @sin(2 * xr[0]) * xr[1] + xr[2] * xr[2];
                    if (!is_test) yr[0] += 0.3 * r.floatNorm(f32);
                },
                .smooth => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = xr[0] * xr[1] + @sin(std.math.pi * xr[2]) * xr[3];
                },
            }
        }
    }
    return s;
}

/// Scores a trained model on the set's test rows (and, for a maze, every
/// pixel centre).
pub fn score(gpa: Allocator, s: *const Set, tr: *const recipe.Trained) !Score {
    const c = s.challenge;
    const out = try gpa.alloc(f32, c.test_rows * s.outputs);
    defer gpa.free(out);
    try tr.predict(gpa, s.tx, c.test_rows, out);
    var res: Score = .{ .value = 0 };
    if (!c.kind.classifies()) {
        var mean: f64 = 0;
        for (s.ty) |v| mean += v;
        mean /= @floatFromInt(c.test_rows);
        var err: f64 = 0;
        var vari: f64 = 0;
        for (out, s.ty) |o, v| {
            err += (o - v) * (o - v);
            vari += (v - mean) * (v - mean);
        }
        res.value = err / vari;
        return res;
    }
    var right: usize = 0;
    for (0..c.test_rows) |r| {
        const o = out[r * s.outputs ..][0..s.outputs];
        const t = s.ty[r * s.outputs ..][0..s.outputs];
        if (std.mem.findMax(f32, o) == std.mem.findMax(f32, t)) right += 1;
    }
    res.value = @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(c.test_rows));
    if (c.kind == .maze) {
        const px = s.px;
        const n = px * px;
        const centres = try gpa.alloc(f32, n * 2);
        defer gpa.free(centres);
        for (0..px) |iy| for (0..px) |ix| {
            const pf: f32 = @floatFromInt(px);
            centres[2 * (iy * px + ix)] = (@as(f32, @floatFromInt(ix)) + 0.5) / pf * 2 - 1;
            centres[2 * (iy * px + ix) + 1] = (@as(f32, @floatFromInt(iy)) + 0.5) / pf * 2 - 1;
        };
        const po = try gpa.alloc(f32, n * 2);
        defer gpa.free(po);
        try tr.predict(gpa, centres, n, po);
        var ok: usize = 0;
        for (0..n) |i| {
            if ((po[2 * i] > po[2 * i + 1]) == s.walls[i]) ok += 1;
        }
        res.pixels = @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(n));
        res.redrawn = ok == n;
    }
    return res;
}

fn spiralPoint(r: std.Random, arms: u32, x: []f32, y: []f32) void {
    const a = r.uintLessThan(u32, arms);
    const t = r.float(f32);
    const ang = t * 3 * 2 * std.math.pi + 2 * std.math.pi * @as(f32, @floatFromInt(a)) / @as(f32, @floatFromInt(arms));
    x[0] = t * @cos(ang);
    x[1] = t * @sin(ang);
    @memset(y, 0);
    y[a] = 1;
}

/// A perfect maze (one path between any two cells) by depth-first carving.
/// Caller frees.
pub fn makeMaze(gpa: Allocator, g: u32, seed: u64) ![]bool {
    const px = 2 * g + 1;
    const walls = try gpa.alloc(bool, px * px);
    errdefer gpa.free(walls);
    @memset(walls, true);
    const seen = try gpa.alloc(bool, g * g);
    defer gpa.free(seen);
    @memset(seen, false);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(seed ^ 0x6d617a65);
    const r = prng.random();
    try stack.append(gpa, 0);
    seen[0] = true;
    walls[px + 1] = false;
    const dirs = [_][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
    while (stack.items.len > 0) {
        const c = stack.items[stack.items.len - 1];
        const cx: i32 = @intCast(c % g);
        const cy: i32 = @intCast(c / g);
        var opts: [4]usize = undefined;
        var n: usize = 0;
        for (dirs, 0..) |d, k| {
            const nx = cx + d[0];
            const ny = cy + d[1];
            if (nx < 0 or ny < 0 or nx >= g or ny >= g) continue;
            if (seen[@as(u32, @intCast(ny)) * g + @as(u32, @intCast(nx))]) continue;
            opts[n] = k;
            n += 1;
        }
        if (n == 0) {
            _ = stack.pop();
            continue;
        }
        const d = dirs[opts[r.uintLessThan(usize, n)]];
        const nx: u32 = @intCast(cx + d[0]);
        const ny: u32 = @intCast(cy + d[1]);
        const ux: u32 = @intCast(cx);
        const uy: u32 = @intCast(cy);
        seen[ny * g + nx] = true;
        walls[(2 * ny + 1) * px + 2 * nx + 1] = false;
        walls[(uy + ny + 1) * px + ux + nx + 1] = false;
        try stack.append(gpa, ny * g + nx);
    }
    return walls;
}

fn isWall(walls: []const bool, px: u32, x: []const f32) bool {
    const pf: f32 = @floatFromInt(px);
    const ix: u32 = @min(px - 1, @as(u32, @trunc(@max(0, (x[0] + 1) * 0.5 * pf))));
    const iy: u32 = @min(px - 1, @as(u32, @trunc(@max(0, (x[1] + 1) * 0.5 * pf))));
    return walls[iy * px + ix];
}

fn galaxy(windings: f32, x: []const f32) f32 {
    const r = @sqrt(x[0] * x[0] + x[1] * x[1]);
    const th = std.math.atan2(x[1], x[0]);
    const bulge = @exp(-r / 0.12);
    // Log spiral: the arm angle grows by 2π·windings from r = 0.05 to 1.
    const b = @log(20.0) / (2 * std.math.pi * windings);
    const phase = th - @log(@max(r, 1e-3) / 0.05) / b;
    const c = 0.5 + 0.5 * @cos(2 * phase); // two arms
    const arm = c * c * c * c * @exp(-r / 0.6) * (1 - @exp(-r / 0.08));
    return bulge + arm;
}

test "a maze is perfect: every cell open, exactly cells - 1 passages, all connected" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 4, 9 }) |g| {
        const w = try makeMaze(a, g, 3);
        defer a.free(w);
        const px = 2 * g + 1;
        var open: usize = 0;
        for (w) |v| open += @intFromBool(!v);
        // g² cells and g² - 1 knocked-down walls between them.
        try std.testing.expectEqual(2 * g * g - 1, open);
        // The border is wall.
        for (0..px) |i| {
            try std.testing.expect(w[i] and w[(px - 1) * px + i] and w[i * px] and w[i * px + px - 1]);
        }
        // Flood fill from the first cell reaches every open pixel.
        const seen = try a.alloc(bool, px * px);
        defer a.free(seen);
        @memset(seen, false);
        var stack: std.ArrayList(usize) = .empty;
        defer stack.deinit(a);
        try stack.append(a, px + 1);
        seen[px + 1] = true;
        var reached: usize = 1;
        while (stack.pop()) |p| {
            for ([_]usize{ p - 1, p + 1, p - px, p + px }) |q| {
                if (!w[q] and !seen[q]) {
                    seen[q] = true;
                    reached += 1;
                    try stack.append(a, q);
                }
            }
        }
        try std.testing.expectEqual(open, reached);
    }
}

test "challenge sets: shapes, one-hot targets, every arm present" {
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .spirals, .level = 5, .rows = 500, .test_rows = 100 });
    defer s.deinit(a);
    try std.testing.expectEqual(5, s.outputs);
    var count: [5]usize = @splat(0);
    for (0..500) |i| {
        var sum: f32 = 0;
        for (s.y[i * 5 ..][0..5], 0..) |v, k| {
            sum += v;
            if (v == 1) count[k] += 1;
        }
        try std.testing.expectEqual(1, sum);
        try std.testing.expect(@abs(s.x[2 * i]) <= 1 and @abs(s.x[2 * i + 1]) <= 1);
    }
    for (count) |c| try std.testing.expect(c > 50);
    try std.testing.expectError(error.BadLevel, make(a, .{ .kind = .spirals, .level = 1 }));
    var g = try make(a, .{ .kind = .galaxy, .level = 2, .rows = 100, .test_rows = 10 });
    defer g.deinit(a);
    try std.testing.expectEqual(.mse, std.meta.activeTag(g.loss()));
}
