// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Model-agnostic inspection (src/inspect.zig) on functions whose answers are known: a linear
//! term's SHAP value is its coefficient times the distance from the background mean, an unused
//! column's is exactly zero, sampling SHAP converges to the exact all-subsets values, and
//! shuffling an unused column costs nothing.

const std = @import("std");
const inspect = @import("../inspect.zig");

const n_cols = 4;

/// A table of rows and a function of them: out0 = 2 x0 + x1 x2 (x3 unused), out1 = -x0 + 1.
const Table = struct {
    x: []const [n_cols]f64,
    evals: usize = 0,

    fn eval(ctx: *anyopaque, from: []const u32, out: []f64) anyerror!void {
        const t: *Table = @ptrCast(@alignCast(ctx));
        const m = from.len / n_cols;
        for (0..m) |j| {
            var v: [n_cols]f64 = undefined;
            for (0..n_cols) |c| v[c] = t.x[from[j * n_cols + c]][c];
            out[j * 2] = 2 * v[0] + v[1] * v[2];
            out[j * 2 + 1] = -v[0] + 1;
        }
        t.evals += m;
    }

    fn model(t: *Table) inspect.Model {
        return .{ .ctx = t, .n_cols = n_cols, .width = 2, .eval = eval };
    }
};

fn makeRows(comptime n: usize, seed: u64) [n][n_cols]f64 {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var rows: [n][n_cols]f64 = undefined;
    for (&rows) |*row| for (row) |*v| {
        v.* = r.float(f64) * 4 - 2;
    };
    return rows;
}

test "exact SHAP: linear terms, an unused column, and the sum to the output" {
    const gpa = std.testing.allocator;
    const rows = makeRows(40, 7);
    var t: Table = .{ .x = &rows };
    const explain_rows = [_]u32{ 0, 1, 2 };
    var bg: [30]u32 = undefined;
    for (&bg, 0..) |*b, i| b.* = @intCast(10 + i);
    var mean0: f64 = 0;
    for (bg) |b| mean0 += rows[b][0] / bg.len;

    var phi: [explain_rows.len * 2 * (n_cols + 1)]f64 = undefined;
    try inspect.exactShap(gpa, t.model(), &explain_rows, &bg, &phi);
    for (explain_rows, 0..) |x, i| {
        const p0 = phi[i * 2 * (n_cols + 1) ..][0 .. n_cols + 1];
        const p1 = phi[i * 2 * (n_cols + 1) + (n_cols + 1) ..][0 .. n_cols + 1];
        try std.testing.expectApproxEqAbs(2 * (rows[x][0] - mean0), p0[0], 1e-9);
        try std.testing.expectApproxEqAbs(-(rows[x][0] - mean0), p1[0], 1e-9);
        try std.testing.expectEqual(@as(f64, 0), p0[3]);
        try std.testing.expectEqual(@as(f64, 0), p1[1]);
        var sum: f64 = 0;
        for (p0) |v| sum += v;
        try std.testing.expectApproxEqAbs(2 * rows[x][0] + rows[x][1] * rows[x][2], sum, 1e-9);
    }
}

test "sampling SHAP: sums exactly, unused column exactly zero, close to the exact values" {
    const gpa = std.testing.allocator;
    const rows = makeRows(60, 11);
    var t: Table = .{ .x = &rows };
    const explain_rows = [_]u32{ 0, 1, 2, 3, 4 };
    var bg: [50]u32 = undefined;
    for (&bg, 0..) |*b, i| b.* = @intCast(10 + i);
    const per = 2 * (n_cols + 1);

    var exact: [explain_rows.len * per]f64 = undefined;
    try inspect.exactShap(gpa, t.model(), &explain_rows, &bg, &exact);
    var est: [explain_rows.len * per]f64 = undefined;
    try inspect.samplingShap(gpa, t.model(), &explain_rows, &bg, 4000, 3, &est);

    for (explain_rows, 0..) |x, i| {
        const e = est[i * per ..][0..per];
        // Values + bias = the output, whatever the sampling noise.
        var sum0: f64 = 0;
        for (e[0 .. n_cols + 1]) |v| sum0 += v;
        try std.testing.expectApproxEqAbs(2 * rows[x][0] + rows[x][1] * rows[x][2], sum0, 1e-9);
        var sum1: f64 = 0;
        for (e[n_cols + 1 ..]) |v| sum1 += v;
        try std.testing.expectApproxEqAbs(-rows[x][0] + 1, sum1, 1e-9);
        // A column the function never reads gains nothing on any step.
        try std.testing.expectEqual(@as(f64, 0), e[3]);
        try std.testing.expectEqual(@as(f64, 0), e[n_cols + 1 + 3]);
        // The estimate against the exact values: noise ~ spread / sqrt(8000).
        for (0..n_cols) |c| try std.testing.expectApproxEqAbs(exact[i * per + c], e[c], 0.08);
    }
}

/// Scores out0 = 2 x0 + x1 x2 against itself (negative mean squared error), with column `col`
/// taken from rows `order`.
const PermCtx = struct {
    x: []const [n_cols]f64,

    fn score(ctx: *anyopaque, col: ?usize, order: []const u32) anyerror!f64 {
        const p: *PermCtx = @ptrCast(@alignCast(ctx));
        var se: f64 = 0;
        for (p.x, 0..) |row, i| {
            var v = row;
            if (col) |c| v[c] = p.x[order[i]][c];
            const y = 2 * row[0] + row[1] * row[2];
            const f = 2 * v[0] + v[1] * v[2];
            se += (f - y) * (f - y);
        }
        return -se / @as(f64, @floatFromInt(p.x.len));
    }
};

test "permutation importance: an unused column costs nothing, the linear one the most" {
    const gpa = std.testing.allocator;
    const rows = makeRows(500, 5);
    var ctx: PermCtx = .{ .x = &rows };
    var mean: [n_cols]f64 = undefined;
    var sd: [n_cols]f64 = undefined;
    const r = try inspect.permutation(gpa, rows.len, n_cols, 5, 9, true, .{ .ctx = &ctx, .score = PermCtx.score }, &mean, &sd);
    try std.testing.expectEqual(@as(f64, 0), r.baseline);
    try std.testing.expectEqual(@as(f64, 0), mean[3]);
    try std.testing.expectEqual(@as(f64, 0), sd[3]);
    // Shuffling x0 costs 4 * 2 var(x0) ~ 8 * 4/3; x1 or x2 costs ~ 2 var(x1) var(x2) ~ 2 * 16/9.
    try std.testing.expect(mean[0] > mean[1] and mean[0] > mean[2]);
    try std.testing.expectApproxEqRel(@as(f64, 8.0 * 4.0 / 3.0), mean[0], 0.15);
    try std.testing.expectApproxEqRel(@as(f64, 2.0 * 16.0 / 9.0), mean[1], 0.2);
}
