// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Cross-validation of a network on a table (the harness of the `tablecv`, `shapes` and
//! `hubgroups` experiments, docs/archive/PLAN-2026-12-15.md E3): rows dealt into `n_folds` parts as zarbor's `cv`
//! deals them, and for each part an encoding fitted on the other parts only. `eachFold` is the
//! loop every table experiment shares; `crossValidate` is the plain network on it.

const std = @import("std");
const tb = @import("table.zig");
const spec = @import("../engine/spec.zig");
const recipe_mod = @import("../engine/recipe.zig");
const runrec = @import("runrec.zig");

pub const n_folds = 5;

pub const Score = struct {
    /// Rows classified right, over every part.
    right: usize = 0,
    rows: usize = 0,
    /// Share right in each part.
    fold: [n_folds]f64 = @splat(0),
    /// Inputs the first part's encoding gave.
    inputs: u32 = 0,
    /// Each part's network scored on the rows it trained on (its early-stopping tenth
    /// included): far above `share` means it memorised.
    train_right: usize = 0,
    train_rows: usize = 0,

    pub fn share(s: Score) f64 {
        return @as(f64, @floatFromInt(s.right)) / @as(f64, @floatFromInt(s.rows));
    }

    pub fn trainShare(s: Score) f64 {
        return @as(f64, @floatFromInt(s.train_right)) / @as(f64, @floatFromInt(s.train_rows));
    }

    /// Standard deviation of the parts' shares.
    pub fn foldSd(s: Score) f64 {
        var mean: f64 = 0;
        for (s.fold) |f| mean += f / n_folds;
        var sq: f64 = 0;
        for (s.fold) |f| sq += (f - mean) * (f - mean);
        return @sqrt(sq / n_folds);
    }
};

/// Each row's class as a number, the classes in sorted order (zarbor's
/// numbering, so the parts come out as zarbor's). Caller frees.
pub fn classNumbers(gpa: std.mem.Allocator, f: *const tb.Frame, label: []const u8) ![]f32 {
    const rows = try tb.allRows(gpa, f.n_rows);
    defer gpa.free(rows);
    // No input columns needed: only the answer.
    const every = try gpa.alloc([]const u8, f.names.len);
    defer gpa.free(every);
    for (every, f.names) |*e, name| e.* = name;
    var t = try tb.Table.fit(gpa, f, rows, .{ .label = label, .drop = every });
    defer t.deinit(gpa);
    const n = t.classes.len;
    const rank = try gpa.alloc(f32, n);
    defer gpa.free(rank);
    for (t.classes, rank) |c, *r| {
        var below: f32 = 0;
        for (t.classes) |other| below += @floatFromInt(@intFromBool(std.mem.lessThan(u8, other, c)));
        r.* = below;
    }
    const y = try gpa.alloc(f32, rows.len * n);
    defer gpa.free(y);
    try t.targets(gpa, f, rows, y);
    const out = try gpa.alloc(f32, rows.len);
    for (out, 0..) |*o, i| o.* = rank[std.mem.findMax(f32, y[i * n ..][0..n])];
    return out;
}

/// The fold loop of every table cross-validation: for each part `k`, the rows of the other
/// parts (`train`), the rows of part `k` (`held`) and an encoding fitted on the training rows
/// only; `ctx.part(k, train, held, &table)` (a `pub fn`) does the rest. The table is freed after the call.
pub fn eachFold(gpa: std.mem.Allocator, f: *const tb.Frame, fold: []const u32, opt: tb.Options, ctx: anytype) !void {
    var train_rows: std.ArrayList(u32) = .empty;
    defer train_rows.deinit(gpa);
    var held_rows: std.ArrayList(u32) = .empty;
    defer held_rows.deinit(gpa);
    for (0..n_folds) |k| {
        train_rows.clearRetainingCapacity();
        held_rows.clearRetainingCapacity();
        for (fold, 0..) |part, row| try (if (part == k) &held_rows else &train_rows).append(gpa, @intCast(row));
        var t = try tb.Table.fit(gpa, f, train_rows.items, opt);
        defer t.deinit(gpa);
        try ctx.part(k, train_rows.items, held_rows.items, &t);
    }
}

/// Trains on four parts and scores the fifth, for each part in turn. With `col`, each part's
/// network goes into a run record, explained on the part it did not train on against
/// `background` of its training rows.
pub fn crossValidate(gpa: std.mem.Allocator, io: std.Io, f: *const tb.Frame, fold: []const u32, opt: tb.Options, recipe: recipe_mod.Recipe, where: recipe_mod.Where, col: ?*runrec.Collector, background: usize) !Score {
    var score: Score = .{};
    var ctx: Plain = .{ .gpa = gpa, .io = io, .f = f, .recipe = recipe, .where = where, .col = col, .background = background, .score = &score };
    try eachFold(gpa, f, fold, opt, &ctx);
    return score;
}

/// `crossValidate`'s work on one part.
const Plain = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    f: *const tb.Frame,
    recipe: recipe_mod.Recipe,
    where: recipe_mod.Where,
    col: ?*runrec.Collector,
    background: usize,
    score: *Score,

    pub fn part(c: *Plain, k: usize, train_rows: []const u32, held_rows: []const u32, t: *const tb.Table) !void {
        const w = t.width();
        const n_out = t.outputs();
        if (k == 0) c.score.inputs = w;
        const x = try c.gpa.alloc(f32, train_rows.len * w);
        defer c.gpa.free(x);
        const y = try c.gpa.alloc(f32, train_rows.len * n_out);
        defer c.gpa.free(y);
        try t.apply(c.gpa, c.f, train_rows, x);
        try t.targets(c.gpa, c.f, train_rows, y);
        const groups = [_]spec.Group{.{ .start = 0, .len = n_out }};
        // Blocks on a table with no grid: the inputs in a line (1 x inputs x 1). Its width is
        // this part's encoding's, so it is set here. A table has no neighbours; this is the
        // control that shows it (experiments/shapes.zig).
        var r = c.recipe;
        if (r.blocks.len > 0 and r.grid == null) r.grid = .{ .h = 1, .w = w, .c = 1 };
        var tr = try recipe_mod.train(c.gpa, c.io, r, .{ .softmax_groups = &groups }, x, y, w, n_out, train_rows.len, c.where);
        defer tr.deinit(c.gpa);
        {
            const nt = train_rows.len;
            const pt = try c.gpa.alloc(f32, nt * n_out);
            defer c.gpa.free(pt);
            try tr.predict(c.gpa, x, nt, pt);
            for (0..nt) |i| c.score.train_right += @intFromBool(std.mem.findMax(f32, pt[i * n_out ..][0..n_out]) == std.mem.findMax(f32, y[i * n_out ..][0..n_out]));
            c.score.train_rows += nt;
        }

        const n_held = held_rows.len;
        const xh = try c.gpa.alloc(f32, n_held * w);
        defer c.gpa.free(xh);
        const yh = try c.gpa.alloc(f32, n_held * n_out);
        defer c.gpa.free(yh);
        const pred = try c.gpa.alloc(f32, n_held * n_out);
        defer c.gpa.free(pred);
        try t.apply(c.gpa, c.f, held_rows, xh);
        try t.targets(c.gpa, c.f, held_rows, yh);
        try tr.predict(c.gpa, xh, n_held, pred);
        var right: usize = 0;
        for (0..n_held) |i| right += @intFromBool(std.mem.findMax(f32, pred[i * n_out ..][0..n_out]) == std.mem.findMax(f32, yh[i * n_out ..][0..n_out]));
        c.score.right += right;
        c.score.rows += n_held;
        c.score.fold[k] = @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(n_held));

        if (c.col) |cl| {
            // The held part, then background rows: the first training rows in the network's
            // own (shuffled) order.
            const n_bg = @min(c.background, train_rows.len);
            const xr = try c.gpa.alloc(f32, (n_held + n_bg) * w);
            defer c.gpa.free(xr);
            @memcpy(xr[0 .. n_held * w], xh);
            for (tr.order[0..n_bg], 0..) |row, i| @memcpy(xr[(n_held + i) * w ..][0..w], x[row * w ..][0..w]);
            try cl.add(.{ .tr = &tr, .t = t, .x = xr, .y = yh, .rows = held_rows, .n_bg = n_bg, .fold = @intCast(k) });
        }
    }
};

test "cross-validation on a small table: a rule in a text column is found, parts are scored apart" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The answer is yes exactly for colour red; `noise` says nothing; some sizes are empty.
    var text: std.Io.Writer.Allocating = .init(a);
    defer text.deinit();
    try text.writer.writeAll("id,colour,size,noise,answer\n");
    var prng: std.Random.DefaultPrng = .init(5);
    const r = prng.random();
    var first_red = false;
    for (0..200) |i| {
        const red = r.boolean();
        if (i == 0) first_red = red;
        try text.writer.print("{d},{s},", .{ i, if (red) "red" else if (r.boolean()) "blue" else "green" });
        if (r.uintLessThan(u8, 5) != 0) try text.writer.print("{d}", .{r.uintLessThan(u8, 50)});
        try text.writer.print(",{c},{s}\n", .{ @as(u8, 'a') + r.uintLessThan(u8, 6), if (red) "yes" else "no" });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "t.csv", .data = text.written() });
    const path = try std.Io.Dir.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "t.csv" });
    defer a.free(path);

    var frame = try tb.readFile(a, io, path, null);
    defer frame.deinit();
    try std.testing.expectEqual(200, frame.n_rows);
    const class = try classNumbers(a, &frame, "answer");
    defer a.free(class);
    // "no" sorts before "yes".
    try std.testing.expectEqual(@as(f32, if (first_red) 1 else 0), class[0]);
    const fold = try tb.folds(a, class, n_folds, 1);
    defer a.free(fold);
    var sizes: [n_folds]usize = @splat(0);
    for (fold) |k| sizes[k] += 1;
    for (sizes) |n| try std.testing.expectEqual(40, n);

    const s = try crossValidate(a, io, &frame, fold, .{ .label = "answer" }, .{ .steps = 400, .layers = &.{8} }, .{}, null, 0);
    try std.testing.expectEqual(200, s.rows);
    try std.testing.expect(s.share() > 0.95);
    // id, colour (3 values + other), size (value, empty flag), noise (6 + other).
    try std.testing.expectEqual(1 + 4 + 2 + 7, s.inputs);
}
