// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Patch shapes on a flat board: which cells should a block see? Grid
//! rules that each read a different neighbourhood (challenges `rule`: the
//! square, the plus, the diagonals, a reach-2 star, the row above) against
//! blocks of every shape (spec.Patch), symmetric and lopsided.
//!
//! 1. Every rule against every shape: boards entirely right, and the
//!    weights each shape actually uses.
//! 2. Training boards needed: the shape matching the rule against a big
//!    5x5 square that sees everything.
//! 3. Let the data choose: train the 5x5 square on each rule and print how
//!    much weight each window position ended up with.
//!
//! Parts 1 and 2 run through `challenges.runMany` (CPU threads and the card).
//!
//!   zig build patches -Doptimize=ReleaseFast && zig-out/bin/patches [maps]
//!   (maps: parts 3 and 4 only)

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const Patch = zn.spec.Patch;

const Shape = struct { name: []const u8, patch: Patch, k: u32, blocks: []const u32 = &.{16} };
const shapes = [_]Shape{
    .{ .name = "square 3x3", .patch = .square, .k = 3 },
    .{ .name = "plus", .patch = .plus, .k = 3 },
    .{ .name = "x", .patch = .x, .k = 3 },
    .{ .name = "above (row above + self)", .patch = .above, .k = 3 },
    .{ .name = "diamond, reach 2", .patch = .diamond, .k = 5 },
    .{ .name = "star, reach 2", .patch = .star, .k = 5 },
    .{ .name = "upper half, reach 2", .patch = .upper_half, .k = 5 },
    .{ .name = "square 5x5", .patch = .square, .k = 5 },
    .{ .name = "two plus blocks", .patch = .plus, .k = 3, .blocks = &.{ 16, 16 } },
};
/// The shape that matches each rule (part 2).
const matched = [_]usize{ 0, 1, 2, 5, 3 };
const big_square = 7;
const data_rows = [_]usize{ 30, 100, 300, 1000 };
const seeds = 3;

fn recipeFor(s: Shape, seed: u64) Recipe {
    return .{ .layers = &.{}, .blocks = s.blocks, .block_k = s.k, .block_patch = s.patch, .steps = 3000, .batch = 64, .seed = 100 + seed };
}

/// Weights a shape's blocks can use (masked ones excluded), output layer included.
fn knobs(t: *const zn.recipe.Trained) usize {
    var n: usize = 0;
    for (t.spec.layers, 0..) |l, i| {
        const cv = l.conv.?;
        n += cv.seen() * t.spec.gridIn(i).c * cv.channels + cv.channels;
    }
    return n;
}

const Run = struct { part: enum { grid, data }, rule: usize, shape: usize, rows: usize, seed: usize };
const Result = struct { cells: f64 = std.math.nan(f64), boards: f64 = std.math.nan(f64), knobs: usize = 0, secs: f64 = 0 };

/// The weights a shape uses, from the network the recipe builds.
fn knobsOf(gpa: std.mem.Allocator, set: *const ch.Set, s: Shape) !usize {
    var r = recipeFor(s, 0);
    r.grid = set.grid;
    const spec = try zn.recipe.specFor(gpa, r, set.loss(), set.inputs, set.outputs);
    defer gpa.free(spec.layers);
    var n: usize = 0;
    for (spec.layers, 0..) |l, i| {
        const cv = l.conv.?;
        n += cv.seen() * spec.gridIn(i).c * cv.channels + cv.channels;
    }
    return n;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len > 2 or (args.len == 2 and !std.mem.eql(u8, args[1], "maps"))) {
        try out.print("usage: patches [maps]\n", .{});
        try out.flush();
        std.process.exit(2);
    }
    if (args.len > 1 and std.mem.eql(u8, args[1], "maps")) {
        // Parts 3 and 4 only.
        const pool = try zn.cpu.Pool.init(gpa, 0);
        defer pool.deinit();
        try maps(gpa, init.io, out, pool);
        try out.flush();
        return;
    }

    var runs: std.ArrayList(Run) = .empty;
    for (0..ch.rules.len) |ru| for (0..shapes.len) |s| for (0..seeds) |sd| {
        try runs.append(arena, .{ .part = .grid, .rule = ru, .shape = s, .rows = 0, .seed = sd });
    };
    for (0..ch.rules.len) |ru| for ([_]usize{ matched[ru], big_square }) |s| for (data_rows) |rows| for (0..seeds) |sd| {
        try runs.append(arena, .{ .part = .data, .rule = ru, .shape = s, .rows = rows, .seed = sd });
    };
    // One set per rule (part 1) and per rule and row count (part 2).
    const grid_sets = try arena.alloc(ch.Set, ch.rules.len);
    const data_sets = try arena.alloc(ch.Set, ch.rules.len * data_rows.len);
    for (0..ch.rules.len) |ru| {
        grid_sets[ru] = try ch.make(arena, .{ .kind = .rule, .level = @intCast(ru), .test_rows = 1000 });
        for (data_rows, 0..) |rows, ri| data_sets[ru * data_rows.len + ri] = try ch.make(arena, .{ .kind = .rule, .level = @intCast(ru), .rows = rows, .test_rows = 1000 });
    }
    // Runs are seed-innermost: job j, seed s is run j * seeds + s.
    const jobs = try arena.alloc(ch.Job, runs.items.len / seeds);
    for (jobs, 0..) |*j, ji| {
        const run = runs.items[ji * seeds];
        var r = recipeFor(shapes[run.shape], 0);
        if (run.part == .data and run.rows < 100) r.holdout = 0.2;
        const set = if (run.part == .grid) &grid_sets[run.rule] else &data_sets[run.rule * data_rows.len + std.mem.findScalar(usize, &data_rows, run.rows).?];
        j.* = .{ .recipe = r, .set = set };
    }
    const outcomes = try arena.alloc(ch.Outcome, runs.items.len);
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const t0 = std.Io.Clock.awake.now(init.io);
    const stats = try ch.runMany(gpa, init.io, jobs, seeds, outcomes, .{ .device = dev });
    const job = .{ .results = try arena.alloc(Result, runs.items.len) };
    for (job.results, outcomes, runs.items) |*res, o, run| {
        res.* = if (o.ok) .{ .cells = o.score.value, .boards = o.score.whole, .knobs = try knobsOf(gpa, &grid_sets[run.rule], shapes[run.shape]), .secs = o.secs } else .{};
    }
    // The maps train one network at a time on the whole pool.
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();

    const Acc = struct { cells: f64 = 0, boards: f64 = 0, knobs: usize = 0, n: f64 = 0 };
    const find = struct {
        fn f(rs: []const Run, res: []const Result, part: @TypeOf(rs[0].part), ru: usize, s: usize, rows: usize) Acc {
            var a: Acc = .{};
            for (rs, res) |r, x| if (r.part == part and r.rule == ru and r.shape == s and r.rows == rows) {
                a.cells += x.cells;
                a.boards += x.boards;
                a.knobs = x.knobs;
                a.n += 1;
            };
            return a;
        }
    }.f;

    try out.print("# Patch shapes on a flat board\n\n10x10 boards, one block of 16 then a 1x1 output block (two blocks for \"two plus\"), at most 3000 steps of 64, 1000 test boards, mean of {d} seeds.\n\n## 1. Boards entirely right, every rule against every shape\n\n| shape (weights used) |", .{seeds});
    for (ch.rules) |ru| try out.print(" {s} |", .{ru.name});
    try out.print("\n| --- |", .{});
    for (ch.rules) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (shapes, 0..) |s, si| {
        const k0 = find(runs.items, job.results, .grid, 0, si, 0);
        try out.print("| {s} ({d}) |", .{ s.name, k0.knobs });
        for (0..ch.rules.len) |ru| {
            const a = find(runs.items, job.results, .grid, ru, si, 0);
            const mark = if (matched[ru] == si) " *" else "";
            try out.print(" {d:.3}{s} |", .{ a.boards / a.n, mark });
        }
        try out.print("\n", .{});
    }
    try out.print("\n(* = the shape that matches the rule.) Cells right, same layout:\n\n| shape |", .{});
    for (ch.rules) |ru| try out.print(" {s} |", .{ru.name});
    try out.print("\n| --- |", .{});
    for (ch.rules) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (shapes, 0..) |s, si| {
        try out.print("| {s} |", .{s.name});
        for (0..ch.rules.len) |ru| {
            const a = find(runs.items, job.results, .grid, ru, si, 0);
            try out.print(" {d:.4} |", .{a.cells / a.n});
        }
        try out.print("\n", .{});
    }

    try out.print("\n## 2. Training boards needed: the matching shape against the 5x5 square (boards entirely right)\n\n| rule | shape |", .{});
    for (data_rows) |rw| try out.print(" {d} boards |", .{rw});
    try out.print("\n| --- | --- |", .{});
    for (data_rows) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (ch.rules, 0..) |ru, rui| {
        for ([_]usize{ matched[rui], big_square }) |s| {
            try out.print("| {s} | {s} |", .{ ru.name, shapes[s].name });
            for (data_rows) |rw| {
                const a = find(runs.items, job.results, .data, rui, s, rw);
                try out.print(" {d:.3} |", .{a.boards / a.n});
            }
            try out.print("\n", .{});
        }
    }

    try maps(gpa, init.io, out, pool);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;
    try out.print("\n{d} runs ({d} on the card in {d} populations; {d:.1} s, plus {d:.1} s of placement trials, through zneuro.runner) plus the maps: {d:.1} s wall\n", .{ runs.items.len, stats.card_runs, stats.card_groups, stats.wall_s, stats.trial_s, wall });
    try out.flush();
}

/// 3. The data chooses: where a trained 5x5 square puts its weight
/// (conv.weightMap). 4. The shape read off that map (conv.maskFrom at 30%
/// of the largest) trained from scratch.
fn maps(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, pool: *zn.cpu.Pool) !void {
    try out.print("\n## 3. Let the data choose: weight per window position of a trained 5x5 square (mean |w| over channels, % of the largest), and 4. that shape trained alone\n", .{});
    for (ch.rules, 0..) |ru, rui| {
        var set = try ch.make(gpa, .{ .kind = .rule, .level = @intCast(rui) });
        defer set.deinit(gpa);
        var tr = try set.train(gpa, io, recipeFor(shapes[big_square], 0), .{ .pool = pool });
        defer tr.deinit(gpa);
        const sc = try ch.score(gpa, &set, &tr);
        const map = try zn.conv.weightMap(gpa, tr.spec, tr.params, 0);
        defer gpa.free(map);
        var top: f64 = 0;
        for (map) |m| top = @max(top, m);
        const mask = zn.conv.maskFrom(map, 0.3);
        try out.print("\n**{s}**: the 5x5 square gets {d:.3} of boards right using {d} weights\n\n```\n", .{ ru.name, sc.whole, knobs(&tr) });
        for (0..5) |ky| {
            for (0..5) |kx| try out.print(" {d:>4.0}", .{100 * map[ky * 5 + kx] / top});
            try out.print("      ", .{});
            for (0..5) |kx| try out.print("{s}", .{if ((mask >> @intCast(ky * 5 + kx)) & 1 == 1) " #" else " ."});
            try out.print("\n", .{});
        }
        var r = recipeFor(shapes[big_square], 1);
        r.block_mask = mask;
        var fitted = try set.train(gpa, io, r, .{ .pool = pool });
        defer fitted.deinit(gpa);
        const sf = try ch.score(gpa, &set, &fitted);
        try out.print("```\nthe shape read off the map (right, # = kept), trained alone: {d:.3} of boards right using {d} weights\n", .{ sf.whole, knobs(&fitted) });
        try out.flush();
    }
}
