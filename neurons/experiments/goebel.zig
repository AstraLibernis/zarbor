// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Can a network build a square packing from its parts? The Göbel strip
//! (zpack, kaggle-squares/solved/goebel45): in a box of side k + 1/√2,
//! k² + j unit squares fit, j = ⌊(√2 − 1)(k − 2)⌋ + 1. Upright squares fill
//! two staircases and two corners; m = k + j − 2 squares at 45° run face to
//! face down the diagonal.
//!
//! The game: for each k the network is shown candidate parts (every upright
//! square on a lattice of a wall, and 45° squares on and beside the
//! diagonal at half steps) and scores each. A builder takes them best first,
//! keeps each one that overlaps nothing taken so far, and stops at k² + j.
//! It wins a size when that many fit, so the box holds the record count.
//! Training uses some k; the test is the k it never saw, between and beyond.
//!
//!   zig build neurons-goebel && zig-out/bin/goebel [OUT.csv | formula OUT.csv]
//! OUT.csv gets every won packing in zpack's submission format, for
//! `zpack score OUT.csv --details D.csv` (an independent check).

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const Allocator = std.mem.Allocator;

const r2 = std.math.sqrt2;
const h2 = std.math.sqrt1_2;

const Part = struct { x: f64, y: f64, tilted: bool };

fn extra(k: u32) u32 {
    return @as(u32, @trunc((r2 - 1) * @as(f64, @floatFromInt(k - 2)))) + 1;
}

fn side(k: u32) f64 {
    return @as(f64, @floatFromInt(k)) + h2;
}

/// The formula's packing for k (caller frees).
fn formula(gpa: Allocator, k: u32) ![]Part {
    const s = side(k);
    var out: std.ArrayList(Part) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, .{ .x = 0.5, .y = 0.5, .tilted = false });
    try out.append(gpa, .{ .x = s - 0.5, .y = s - 0.5, .tilted = false });
    for (0..k - 1) |i| for (0..k - 1 - i) |r| {
        const fi: f64 = @floatFromInt(i);
        const fr: f64 = @floatFromInt(r);
        try out.append(gpa, .{ .x = 0.5 + fi, .y = s - 0.5 - fr, .tilted = false });
        try out.append(gpa, .{ .x = s - 0.5 - fi, .y = 0.5 + fr, .tilted = false });
    };
    const m = k + extra(k) - 2;
    for (0..m) |t| {
        const c = s / 2 + (@as(f64, @floatFromInt(t)) - @as(f64, @floatFromInt(m - 1)) / 2) * h2;
        try out.append(gpa, .{ .x = c, .y = c, .tilted = true });
    }
    return out.toOwnedSlice(gpa);
}

/// Every candidate part for k (caller frees): upright squares on the
/// lattices of the walls, 45° squares along the diagonal at half steps and
/// shifted across it.
fn candidates(gpa: Allocator, k: u32) ![]Part {
    const s = side(k);
    var lat: std.ArrayList(f64) = .empty;
    defer lat.deinit(gpa);
    for (0..k) |i| {
        const fi: f64 = @floatFromInt(i);
        for ([_]f64{ 0.5 + fi, s - 0.5 - fi }) |v| {
            for (lat.items) |u| {
                if (@abs(u - v) < 1e-9) break;
            } else try lat.append(gpa, v);
        }
    }
    var out: std.ArrayList(Part) = .empty;
    errdefer out.deinit(gpa);
    for (lat.items) |x| for (lat.items) |y| try out.append(gpa, .{ .x = x, .y = y, .tilted = false });
    const half: f64 = h2 / 2.0;
    var u: i32 = -@as(i32, @trunc(s / 2 / half));
    while (@as(f64, @floatFromInt(u)) * half <= s / 2) : (u += 1) {
        const c = s / 2 + @as(f64, @floatFromInt(u)) * half;
        for ([_]f64{ 0, 0.25, -0.25, 0.5, -0.5 }) |d| {
            const p: Part = .{ .x = c + d * h2, .y = c - d * h2, .tilted = true };
            if (inside(p, s)) try out.append(gpa, p);
        }
    }
    return out.toOwnedSlice(gpa);
}

fn corners(p: Part) [4][2]f64 {
    var out: [4][2]f64 = undefined;
    const a: f64 = if (p.tilted) std.math.pi / 4.0 else 0;
    const c = @cos(a) * 0.5;
    const sn = @sin(a) * 0.5;
    const local = [4][2]f64{ .{ -1, -1 }, .{ 1, -1 }, .{ 1, 1 }, .{ -1, 1 } };
    for (local, &out) |l, *o| o.* = .{ p.x + l[0] * c - l[1] * sn, p.y + l[0] * sn + l[1] * c };
    return out;
}

const tol = 1e-7;

fn inside(p: Part, s: f64) bool {
    for (corners(p)) |c| if (c[0] < -tol or c[1] < -tol or c[0] > s + tol or c[1] > s + tol) return false;
    return true;
}

/// Do two unit squares overlap by more than `tol` (touching is fine)?
fn overlap(a: Part, b: Part) bool {
    if (@abs(a.x - b.x) > 1.5 or @abs(a.y - b.y) > 1.5) return false;
    const ca = corners(a);
    const cb = corners(b);
    for ([_]Part{ a, b }) |p| {
        const ang: f64 = if (p.tilted) std.math.pi / 4.0 else 0;
        for ([_][2]f64{ .{ @cos(ang), @sin(ang) }, .{ -@sin(ang), @cos(ang) } }) |ax| {
            var lo_a = std.math.inf(f64);
            var hi_a = -std.math.inf(f64);
            var lo_b = std.math.inf(f64);
            var hi_b = -std.math.inf(f64);
            for (ca, cb) |pa, pb| {
                const da = pa[0] * ax[0] + pa[1] * ax[1];
                const db = pb[0] * ax[0] + pb[1] * ax[1];
                lo_a = @min(lo_a, da);
                hi_a = @max(hi_a, da);
                lo_b = @min(lo_b, db);
                hi_b = @max(hi_b, db);
            }
            if (hi_a - lo_b <= tol or hi_b - lo_a <= tol) return false;
        }
    }
    return true;
}

fn same(a: Part, b: Part) bool {
    return a.tilted == b.tilted and @abs(a.x - b.x) < 1e-9 and @abs(a.y - b.y) < 1e-9;
}

const inputs = 6;

fn features(p: Part, k: u32, out: []f32) void {
    const s = side(k);
    const sc = 1.0 / 32.0;
    out[0] = @floatCast(p.x * sc);
    out[1] = @floatCast(p.y * sc);
    out[2] = @floatCast((s - p.x) * sc);
    out[3] = @floatCast((s - p.y) * sc);
    out[4] = if (p.tilted) 1 else 0;
    out[5] = @floatCast(@as(f64, @floatFromInt(k)) * sc);
}

/// Greedy build from scores: best first, keep what fits. Returns how many
/// The exact check for `zneuro.assemble`: a candidate fits when it overlaps
/// no square placed so far (every candidate is inside the box already).
const Fit = struct {
    cand: []const Part,

    pub fn fits(f: Fit, placed: []const usize, part: usize) bool {
        const p = f.cand[part];
        for (placed) |q| if (overlap(p, f.cand[q])) return false;
        return true;
    }
};

/// How many placed parts the formula has.
fn formulaParts(cand: []const Part, placed: []const usize, truth: []const Part) usize {
    var right: usize = 0;
    for (placed) |i| for (truth) |t| {
        if (same(cand[i], t)) {
            right += 1;
            break;
        }
    };
    return right;
}

const k_lo = 2;
const k_hi = 31;
const test_ks = [_]u32{ 4, 9, 14, 19, 24, 29, 30, 31 };

fn isTest(k: u32) bool {
    return std.mem.findScalar(u32, &test_ks, k) != null;
}

const Setting = struct { name: []const u8, recipe: zn.recipe.Recipe };
const settings = [_]Setting{
    .{ .name = "relu 128x3 + cosine", .recipe = .{ .layers = &.{ 128, 128, 128 }, .steps = 40_000, .batch = 64, .schedule = .{ .cosine = .{} } } },
    .{ .name = "softplus 128x3 + cosine", .recipe = .{ .layers = &.{ 128, 128, 128 }, .act = .softplus, .steps = 40_000, .batch = 64, .schedule = .{ .cosine = .{} } } },
};
const seeds = 3;

/// The builders compared on the same scores.
const Builder = enum {
    greedy,
    repair,

    fn run(b: Builder, gpa: Allocator, f: Fit, sc: []const f32, target: usize) !zn.assemble.Result {
        return switch (b) {
            .greedy => zn.assemble.greedy(gpa, f, sc, target),
            .repair => zn.assemble.repair(gpa, f, sc, target, .{ .tries = 64, .rounds = 64 }),
        };
    }
};
const builders = [_]Builder{ .greedy, .repair };

fn writeCsv(w: *std.Io.Writer, k: u32, parts: []const Part) !void {
    // Spread every centre by 1 + 1e-8 about the origin: touching squares
    // move apart by about 1e-8 times their distance (the scorer wants a gap).
    const f = 1 + 1e-8;
    for (parts, 0..) |p, i| {
        const angle: f64 = if (p.tilted) std.math.pi / 4.0 else 0.0;
        try w.print("{d},{d},{d:.17},{d:.17},{d:.17}\n", .{ k * k + extra(k), i, p.x * f, p.y * f, angle });
    }
}

pub fn main(init: std.process.Init) !void {
    version.answer(init, "goebel");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    // [OUT.csv] or `formula OUT.csv`; a lone `formula` would otherwise train
    // and then write the packings to a file named "formula".
    const is_formula = args.len > 1 and std.mem.eql(u8, args[1], "formula");
    if (args.len > 3 or (is_formula and args.len != 3) or (!is_formula and args.len == 3)) {
        try out.print("usage: goebel [OUT.csv | formula OUT.csv]\n", .{});
        try out.flush();
        std.process.exit(2);
    }

    // The formula and the candidates per k; the formula must be among them,
    // fit the box, and overlap nowhere (checked here before any training).
    var truth: [k_hi + 1][]Part = undefined;
    var cand: [k_hi + 1][]Part = undefined;
    var label: [k_hi + 1][]bool = undefined;
    var rows: usize = 0;
    for (k_lo..k_hi + 1) |ku| {
        const k: u32 = @intCast(ku);
        truth[k] = try formula(arena, k);
        if (truth[k].len != k * k + extra(k)) return error.FormulaCount;
        for (truth[k], 0..) |a, i| {
            if (!inside(a, side(k))) return error.FormulaOutside;
            for (truth[k][i + 1 ..]) |b| if (overlap(a, b)) return error.FormulaOverlap;
        }
        cand[k] = try candidates(arena, k);
        label[k] = try arena.alloc(bool, cand[k].len);
        var found: usize = 0;
        for (cand[k], label[k]) |c, *l| {
            l.* = false;
            for (truth[k]) |t| if (same(c, t)) {
                l.* = true;
                found += 1;
                break;
            };
        }
        if (found != truth[k].len) return error.FormulaNotInCandidates;
        if (!isTest(k)) rows += cand[k].len;
    }
    try out.print("formula checked for k = {d}..{d}: counts, inside the box, no overlaps, all among the candidates\n", .{ k_lo, k_hi });
    if (args.len > 2 and std.mem.eql(u8, args[1], "formula")) {
        // `formula OUT.csv`: the formula's packings alone, for zpack score.
        var f: std.Io.Writer.Allocating = .init(gpa);
        defer f.deinit();
        try f.writer.print("n,square_id,x,y,angle\n", .{});
        for (k_lo..k_hi + 1) |ku| try writeCsv(&f.writer, @intCast(ku), truth[ku]);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[2], .data = f.written() });
        try out.print("written to {s}\n", .{args[2]});
        try out.flush();
        return;
    }

    // The formula itself through the builder (scores = labels): the
    // builder can win every size when the network is perfect.
    for (k_lo..k_hi + 1) |ku| {
        const k: u32 = @intCast(ku);
        const sc = try arena.alloc(f32, cand[k].len);
        for (sc, label[k]) |*v, l| v.* = if (l) 1 else -1;
        var b = try zn.assemble.greedy(gpa, Fit{ .cand = cand[k] }, sc, truth[k].len);
        defer b.deinit(gpa);
        if (!b.complete or formulaParts(cand[k], b.placed, truth[k]) != truth[k].len) return error.PerfectScoresDoNotBuild;
    }
    try out.print("perfect scores rebuild every size\n", .{});

    const x = try arena.alloc(f32, rows * inputs);
    const y = try arena.alloc(f32, rows * 2);
    var at: usize = 0;
    var pos: usize = 0;
    for (k_lo..k_hi + 1) |ku| {
        const k: u32 = @intCast(ku);
        if (isTest(k)) continue;
        for (cand[k], label[k]) |c, l| {
            features(c, k, x[at * inputs ..][0..inputs]);
            y[2 * at] = if (l) 0 else 1;
            y[2 * at + 1] = if (l) 1 else 0;
            if (l) pos += 1;
            at += 1;
        }
    }
    try out.print("{d} training candidates ({d} in the formula) from {d} sizes; test k:", .{ rows, pos, k_hi - k_lo + 1 - test_ks.len });
    for (test_ks) |k| try out.print(" {d}", .{k});
    try out.print("\n", .{});

    var csv_buf: std.ArrayList(u8) = .empty;
    defer csv_buf.deinit(gpa);
    var csv: std.Io.Writer.Allocating = .fromArrayList(gpa, &csv_buf);
    defer csv.deinit();
    try csv.writer.print("n,square_id,x,y,angle\n", .{});
    var won_any: [k_hi + 1]bool = @splat(false);

    const groups = [_]zn.spec.Group{.{ .start = 0, .len = 2 }};
    const pool = try zn.cpu.Pool.init(gpa, 0);
    defer pool.deinit();
    var won_total: [builders.len]usize = @splat(0);
    for (settings) |st| {
        try out.print("\n## {s}\n\n| seed | builder | training sizes won | unseen k: placed/target (formula parts) |\n| --- | --- | ---: | --- |\n", .{st.name});
        for (0..seeds) |seed| {
            var r = st.recipe;
            r.seed = 200 + seed;
            var tr = try zn.recipe.train(gpa, io, r, .{ .softmax_groups = &groups }, x, y, inputs, 2, rows, .{ .pool = pool });
            defer tr.deinit(gpa);
            // Scores once per size, then every builder on the same scores.
            var scores: [k_hi + 1][]f32 = undefined;
            for (k_lo..k_hi + 1) |ku| {
                const k: u32 = @intCast(ku);
                const n_c = cand[k].len;
                const fx = try arena.alloc(f32, n_c * inputs);
                for (cand[k], 0..) |c, i| features(c, k, fx[i * inputs ..][0..inputs]);
                const o = try arena.alloc(f32, n_c * 2);
                try tr.predict(gpa, fx, n_c, o);
                scores[k] = try arena.alloc(f32, n_c);
                for (scores[k], 0..) |*v, i| v.* = o[2 * i + 1] - o[2 * i];
            }
            for (builders, 0..) |bd, bi| {
                var train_won: usize = 0;
                var line: std.Io.Writer.Allocating = .init(gpa);
                defer line.deinit();
                for (k_lo..k_hi + 1) |ku| {
                    const k: u32 = @intCast(ku);
                    // Repair costs up to tries x rounds builds: unseen sizes only.
                    if (bd == .repair and !isTest(k)) continue;
                    var b = try bd.run(gpa, .{ .cand = cand[k] }, scores[k], truth[k].len);
                    defer b.deinit(gpa);
                    if (isTest(k)) {
                        try line.writer.print(" {d}: {d}/{d} ({d}){s};", .{ k, b.placed.len, truth[k].len, formulaParts(cand[k], b.placed, truth[k]), if (b.complete) " WON" else "" });
                        if (b.complete) won_total[bi] += 1;
                    } else if (b.complete) train_won += 1;
                    if (b.complete and !won_any[k]) {
                        won_any[k] = true;
                        const parts = try arena.alloc(Part, b.placed.len);
                        for (parts, b.placed) |*p, i| p.* = cand[k][i];
                        try writeCsv(&csv.writer, k, parts);
                    }
                }
                if (bd == .repair) {
                    try out.print("| {d} | {t} | - |{s} |\n", .{ seed, bd, line.written() });
                } else try out.print("| {d} | {t} | {d}/{d} |{s} |\n", .{ seed, bd, train_won, k_hi - k_lo + 1 - test_ks.len, line.written() });
                try out.flush();
            }
        }
    }
    try out.print("\nunseen sizes won, over every setting and seed (of {d}):", .{settings.len * seeds * test_ks.len});
    for (builders, won_total) |bd, n| try out.print(" {t} {d};", .{ bd, n });
    try out.print("\n", .{});
    if (args.len > 1) {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = csv.written() });
        try out.print("\nwon packings written to {s}\n", .{args[1]});
    }
    try out.flush();
}
