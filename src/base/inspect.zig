// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Model-agnostic inspection: what a model relies on, asked only through its predictions, so
//! the same code explains a tree ensemble, a linear model or a neural network (zneuro imports
//! this module). Two measures:
//!
//! - **Permutation importance**: how much the score drops when one column's values are shuffled
//!   across rows, breaking its link to the answer. Measured on rows the model did not train on,
//!   it says what the model needs to generalise, not what it memorised.
//! - **Sampling SHAP** (Štrumbelj and Kononenko, 2014): each column's share of one row's
//!   prediction, by averaging the change from adding that column's value over random column
//!   orders and random background rows. This is interventional SHAP (absent columns take a
//!   background row's values); zarbor's exact TreeSHAP (explain.zig) is path-dependent, so the
//!   two agree on independent columns and may differ on correlated ones.
//!
//! The caller owns the data. Columns are whatever the caller says they are: a raw table column
//! may be several model inputs (a one-hot group), and it is shuffled or swapped as one.

const std = @import("std");
const Allocator = std.mem.Allocator;

// ------------------------------------------------------------ permutation

/// Scores the model on the caller's rows with column `col` taken from rows `order` (row `i`
/// gets row `order[i]`'s value of `col`, every other column its own), or unchanged when `col`
/// is null.
pub const Scorer = struct {
    ctx: *anyopaque,
    score: *const fn (ctx: *anyopaque, col: ?usize, order: []const u32) anyerror!f64,
};

pub const PermutationResult = struct {
    /// The score with nothing shuffled.
    baseline: f64,
};

/// Permutation importance of `n_cols` columns over `n_rows` rows: `repeats` shuffles each, the
/// drop's mean into `mean` and its sample sd (NaN for one repeat) into `sd`. A drop is
/// positive when shuffling hurts: `baseline - shuffled` when higher scores are better,
/// `shuffled - baseline` when lower are.
pub fn permutation(
    gpa: Allocator,
    n_rows: usize,
    n_cols: usize,
    repeats: usize,
    seed: u64,
    higher_is_better: bool,
    s: Scorer,
    mean: []f64,
    sd: []f64,
) !PermutationResult {
    std.debug.assert(mean.len == n_cols and sd.len == n_cols and repeats > 0);
    const base = try s.score(s.ctx, null, &.{});
    const order = try gpa.alloc(u32, n_rows);
    defer gpa.free(order);
    const drops = try gpa.alloc(f64, repeats);
    defer gpa.free(drops);
    var prng: std.Random.DefaultPrng = .init(seed);
    const rnd = prng.random();
    for (0..n_cols) |c| {
        for (drops) |*d| {
            for (order, 0..) |*o, i| o.* = @intCast(i);
            rnd.shuffle(u32, order);
            const v = try s.score(s.ctx, c, order);
            d.* = if (higher_is_better) base - v else v - base;
        }
        mean[c], sd[c] = meanSd(drops);
    }
    return .{ .baseline = base };
}

fn meanSd(xs: []const f64) struct { f64, f64 } {
    var sum: f64 = 0;
    for (xs) |x| sum += x;
    const m = sum / @as(f64, @floatFromInt(xs.len));
    if (xs.len < 2) return .{ m, std.math.nan(f64) };
    var ss: f64 = 0;
    for (xs) |x| ss += (x - m) * (x - m);
    return .{ m, @sqrt(ss / @as(f64, @floatFromInt(xs.len - 1))) };
}

// ------------------------------------------------------------ sampling SHAP

/// A model asked about mixed rows: mixed row `j` takes column `c`'s value from the caller's row
/// `from[j * n_cols + c]`. `eval` writes `width` raw outputs per mixed row into `out` (the
/// scale the SHAP values add up on: log-odds, class scores, a value).
pub const Model = struct {
    ctx: *anyopaque,
    n_cols: usize,
    width: usize,
    eval: *const fn (ctx: *anyopaque, from: []const u32, out: []f64) anyerror!void,
};

/// SHAP values of `rows`, against the background rows `background` (indices into the same
/// caller's table), into `out`: per row and output, one value per column, then the bias
/// (`width * (n_cols + 1)` per row, as explain.zig's `treeShap`). `samples` column orders per
/// row, each used forwards and backwards (antithetic), each with its own background row.
/// For each row and output, the values plus the bias equal the model's output exactly; the
/// values themselves carry sampling noise that shrinks as 1/sqrt(samples).
pub fn samplingShap(
    gpa: Allocator,
    m: Model,
    rows: []const u32,
    background: []const u32,
    samples: usize,
    seed: u64,
    out: []f64,
) !void {
    const c = m.n_cols;
    const k = m.width;
    std.debug.assert(out.len == rows.len * k * (c + 1) and background.len > 0 and samples > 0);
    // Per pass: the background row, then one more column of `x` per step: c + 1 mixed rows.
    const passes = 2 * samples;
    const per_row = passes * (c + 1);
    const from = try gpa.alloc(u32, per_row * c);
    defer gpa.free(from);
    const vals = try gpa.alloc(f64, per_row * k);
    defer gpa.free(vals);
    // Each pass's column order: step t + 1 adds column `orders[pass * c + t]` from `x`.
    const orders = try gpa.alloc(usize, passes * c);
    defer gpa.free(orders);
    var prng: std.Random.DefaultPrng = .init(seed);
    const rnd = prng.random();

    for (rows, 0..) |x, ri| {
        // Build every pass's mixed rows: a random order, then the same order backwards.
        for (0..samples) |s| {
            const fwd = orders[2 * s * c ..][0..c];
            const bwd = orders[(2 * s + 1) * c ..][0..c];
            for (fwd, 0..) |*p, i| p.* = i;
            rnd.shuffle(usize, fwd);
            for (bwd, 0..) |*p, i| p.* = fwd[c - 1 - i];
        }
        for (0..passes) |pass| {
            const z = background[rnd.uintLessThan(usize, background.len)];
            const order = orders[pass * c ..][0..c];
            for (0..c + 1) |step| {
                const row = from[(pass * (c + 1) + step) * c ..][0..c];
                @memset(row, z);
                for (order[0..step]) |col| row[col] = x;
            }
        }
        try m.eval(m.ctx, from, vals);

        const phi = out[ri * k * (c + 1) ..][0 .. k * (c + 1)];
        @memset(phi, 0);
        const n: f64 = @floatFromInt(passes);
        for (0..passes) |pass| {
            for (orders[pass * c ..][0..c], 0..) |col, t| {
                for (0..k) |o| {
                    const before = vals[(pass * (c + 1) + t) * k + o];
                    const after = vals[(pass * (c + 1) + t + 1) * k + o];
                    phi[o * (c + 1) + col] += (after - before) / n;
                }
            }
            for (0..k) |o| phi[o * (c + 1) + c] += vals[(pass * (c + 1)) * k + o] / n;
        }
    }
}

/// Exact interventional Shapley values by every subset of columns, against `background`:
/// `2^n_cols` subsets per background row, so only for few columns (tests, and checks of the
/// sampling estimate). Laid out as `samplingShap`'s.
pub fn exactShap(gpa: Allocator, m: Model, rows: []const u32, background: []const u32, out: []f64) !void {
    const c = m.n_cols;
    const k = m.width;
    std.debug.assert(c <= 16 and out.len == rows.len * k * (c + 1));
    const n_sub: usize = @as(usize, 1) << @intCast(c);
    const from = try gpa.alloc(u32, n_sub * c);
    defer gpa.free(from);
    const vals = try gpa.alloc(f64, n_sub * k);
    defer gpa.free(vals);
    // v(S) averaged over the background: n_sub values per output.
    const v = try gpa.alloc(f64, n_sub * k);
    defer gpa.free(v);
    // Shapley weight |S|! (c - |S| - 1)! / c! by subset size.
    const w = try gpa.alloc(f64, c);
    defer gpa.free(w);
    for (w, 0..) |*x, size| x.* = fact(size) * fact(c - size - 1) / fact(c);

    for (rows, 0..) |x, ri| {
        @memset(v, 0);
        for (background) |z| {
            for (0..n_sub) |mask| for (0..c) |col| {
                from[mask * c + col] = if ((mask >> @intCast(col)) & 1 == 1) x else z;
            };
            try m.eval(m.ctx, from, vals);
            for (v, vals) |*a, b| a.* += b / @as(f64, @floatFromInt(background.len));
        }
        const phi = out[ri * k * (c + 1) ..][0 .. k * (c + 1)];
        @memset(phi, 0);
        for (0..k) |o| {
            for (0..c) |col| {
                const bit = @as(usize, 1) << @intCast(col);
                for (0..n_sub) |mask| {
                    if (mask & bit != 0) continue;
                    phi[o * (c + 1) + col] += w[@popCount(mask)] * (v[(mask | bit) * k + o] - v[mask * k + o]);
                }
            }
            phi[o * (c + 1) + c] = v[0 * k + o];
        }
    }
}

fn fact(n: usize) f64 {
    var r: f64 = 1;
    var i: usize = 2;
    while (i <= n) : (i += 1) r *= @floatFromInt(i);
    return r;
}
