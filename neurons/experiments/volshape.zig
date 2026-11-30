// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Does the shape of a stack of boards matter? (docs/PLAN.md D2b; owner
//! 2026-11-30: "Im curious if stacking boards in different 3d shapes
//! (start with cubes) makes any difference".)
//!
//! One rule, 3D Life B5/S45 (volumes.zig), learned by one 3x3x3 block of 16
//! then a 1x1 answer per cell. What changes is only the stack: cubes 4, 6
//! and 8 on a side, then boxes of the same 512 cells in different shapes,
//! down to a single 16x32 board. Held equal across stacks:
//!
//! - the training data in cells (budgets of 512 to 16,384 cells: one 8x8x8
//!   is as much data as eight 4x4x4s), rounded to whole volumes;
//! - the cells per training step (about 4,096, fewer when the budget is
//!   smaller), the steps (3,000), the window, the network;
//! - the test data in cells (131,072 per stack).
//!
//! Every run draws its own data and its own start (seed s: data s, network
//! 100 + s), 5 runs per stack and budget. Score: share of test cells right
//! (a bigger volume is harder to get entirely right just for being
//! bigger, so whole volumes are shown but not compared across sizes), next
//! to the share an "every cell dead" answer gets on the same test cells.
//!
//! `focus`: the budgets where learning sets in (2,048 and 3,072 cells), 20
//! runs, five stacks, with 95% intervals.
//!
//! `transfer`: a block trained on one stack (4x4x4, 8x8x8, a 2x16x16
//! sheet, a single 1x16x32 board), played unchanged on others
//! (Trained.regrid): 4x4x4, 8x8x8, 16x16x16 and the 4x8x16 box.
//!
//!   zig build volshape && zig-out/bin/volshape [focus | transfer] [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const header = "date\tcommit\tdirty\tstack\tbudget_cells\ttrain_cells\truns\tcells_right\tcells_sd\tcells_median\twhole\tall_dead\tsecs\n";
const history_path = "docs/history/volshape.tsv";

const Stack = struct { name: []const u8, vol: [3]u32 };

const stacks = [_]Stack{
    .{ .name = "cube 4x4x4", .vol = .{ 4, 4, 4 } },
    .{ .name = "cube 6x6x6", .vol = .{ 6, 6, 6 } },
    .{ .name = "cube 8x8x8", .vol = .{ 8, 8, 8 } },
    .{ .name = "box 4x8x16", .vol = .{ 4, 8, 16 } },
    .{ .name = "box 16x8x4 (the same, on its side)", .vol = .{ 16, 8, 4 } },
    .{ .name = "sheet 2x16x16", .vol = .{ 2, 16, 16 } },
    .{ .name = "tower 16x16x2 (the same, on its side)", .vol = .{ 16, 16, 2 } },
    .{ .name = "one board 1x16x32", .vol = .{ 1, 16, 32 } },
};
/// Which stacks, budgets (training cells) and how many runs of each.
const Sweep = struct { stacks: []const Stack, budgets: []const usize, runs: usize };

/// Every stack across the budgets, 5 runs.
const full_sweep: Sweep = .{ .stacks = &stacks, .budgets = &.{ 512, 1024, 2048, 4096, 16384 }, .runs = 5 };

/// `focus`: the budgets where the full sweep moves from guessing to the
/// rule (2,048 and 3,072 cells), 20 runs, the stacks that differed there.
const focus_sweep: Sweep = .{ .stacks = &.{ stacks[0], stacks[2], stacks[3], stacks[5], stacks[7] }, .budgets = &.{ 2048, 3072 }, .runs = 20 };
pub const steps = 3000;
pub const cells_per_step = 4096;
pub const test_cells = 131072;

pub fn cellsOf(v: [3]u32) usize {
    return @as(usize, v[0]) * v[1] * v[2];
}

/// One 3x3x3 cube block of 16 then a 1x1 answer per cell, about
/// `cells_per_step` cells a step, nothing held back (volwindow changes
/// the window).
pub fn recipeFor(train_vols: usize, cells: usize, n_steps: usize, run: usize) Recipe {
    const per_step = @max(1, @min(train_vols, (cells_per_step + cells / 2) / cells));
    return .{
        .layers = &.{},
        .blocks = &.{16},
        .block_k = 3,
        .block_solid = .cube,
        .batch = per_step,
        .steps = n_steps,
        .holdout = 0,
        .seed = 100 + run,
        .shuffle_seed = 100 + run,
    };
}

/// Share of the test cells whose answer is "dead".
pub fn allDead(s: *const ch.Set) f64 {
    var dead: usize = 0;
    const n = s.challenge.test_rows * s.groups.len;
    for (0..n) |c| {
        if (s.ty[2 * c] > 0.5) dead += 1;
    }
    return @as(f64, @floatFromInt(dead)) / @as(f64, @floatFromInt(n));
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var dry = false;
    var transfer = false;
    var focus = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
        } else if (std.mem.eql(u8, a, "transfer")) {
            transfer = true;
        } else if (std.mem.eql(u8, a, "focus")) {
            focus = true;
        } else {
            try out.print("usage: volshape [focus | transfer] [dry]\n", .{});
            try out.flush();
            std.process.exit(2);
        }
    }
    if (transfer) return transferMode(gpa, io, out, dry);
    const sw: Sweep = if (focus) focus_sweep else full_sweep;
    const sw_stacks: []const Stack = if (dry) sw.stacks[0..2] else sw.stacks;
    const sw_budgets: []const usize = if (dry) sw.budgets[0..1] else sw.budgets;
    const n_stacks = sw_stacks.len;
    const n_budgets = sw_budgets.len;
    const n_runs: usize = if (dry) 2 else sw.runs;
    const n_steps: usize = if (dry) steps / 10 else steps;

    // One set per (stack, budget, run): each run its own data.
    const n_jobs = n_stacks * n_budgets * n_runs;
    const sets = try arena.alloc(ch.Set, n_jobs);
    const jobs = try arena.alloc(ch.Job, n_jobs);
    const train_cells = try arena.alloc(usize, n_stacks * n_budgets);
    for (0..n_stacks) |si| for (0..n_budgets) |bi| for (0..n_runs) |ri| {
        const v = sw_stacks[si].vol;
        const cells = cellsOf(v);
        const vols = @max(1, (sw_budgets[bi] + cells / 2) / cells);
        train_cells[si * n_budgets + bi] = vols * cells;
        const j = (si * n_budgets + bi) * n_runs + ri;
        sets[j] = try ch.make(arena, .{ .kind = .volume, .level = 0, .vol = v, .rows = vols, .test_rows = @max(1, test_cells / cells), .seed = ri + 1 });
        jobs[j] = .{ .recipe = recipeFor(vols, cells, n_steps, ri), .set = &sets[j] };
    };
    const outcomes = try arena.alloc(ch.Outcome, n_jobs);
    // Every CPU thread and the card (volumes run there since D3).
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const st = try ch.runMany(gpa, io, jobs, 1, outcomes, .{ .device = dev });

    const stamp = try history.stampNow(arena, io);
    var lines: std.Io.Writer.Allocating = .init(arena);
    try out.print("# Does the stack's shape matter? 3D Life, one 3x3x3 block of 16 ({s})\n\n{d} runs in {d:.1} s ({s}, {s}{s}). {d} steps, about {d} cells per step, {d} test cells per stack, {d} runs per cell of the table (own data, own start).\n\nShare of test cells right: mean over runs, its 95% interval (mean +- 1.96 sd / sqrt(runs)), and errors per 1,000 cells. \"All dead\": what answering dead everywhere scores on the same test cells.\n\n", .{
        if (focus) "focus" else "full", n_jobs, st.wall_s, stamp.date, stamp.commit, if (stamp.dirty) ", uncommitted changes" else "", n_steps, cells_per_step, test_cells, n_runs,
    });
    try out.print("| stack | all dead |", .{});
    for (sw_budgets) |b| try out.print(" {d} cells |", .{b});
    try out.print("\n| --- | ---: |", .{});
    for (0..n_budgets) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    const vals = try arena.alloc(f64, n_runs);
    for (0..n_stacks) |si| {
        try out.print("| {s} | {d:.3} |", .{ sw_stacks[si].name, allDead(&sets[si * n_budgets * n_runs]) });
        for (0..n_budgets) |bi| {
            var whole: f64 = 0;
            var secs: f64 = 0;
            var ok: usize = 0;
            for (0..n_runs) |ri| {
                const o = outcomes[(si * n_budgets + bi) * n_runs + ri];
                vals[ri] = if (o.ok) o.score.value else std.math.nan(f64);
                if (o.ok) {
                    whole += o.score.whole;
                    secs += o.secs;
                    ok += 1;
                }
            }
            var mean: f64 = 0;
            for (vals[0..n_runs]) |v| if (!std.math.isNan(v)) {
                mean += v;
            };
            const okf: f64 = @floatFromInt(@max(ok, 1));
            mean /= okf;
            var sd: f64 = 0;
            for (vals[0..n_runs]) |v| if (!std.math.isNan(v)) {
                sd += (v - mean) * (v - mean);
            };
            sd = @sqrt(sd / @max(okf - 1, 1));
            const half = 1.96 * sd / @sqrt(okf);
            const med = history.median(vals[0..n_runs]);
            try out.print(" {d:.4} [{d:.4}, {d:.4}] {d:.1}/1k |", .{ mean, mean - half, @min(1, mean + half), (1 - mean) * 1000 });
            try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.3}\n", .{
                stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", sw_stacks[si].name, sw_budgets[bi],                          train_cells[si * n_budgets + bi], ok,
                mean,       sd,           med,                              whole / okf,        allDead(&sets[si * n_budgets * n_runs]), secs / okf,
            });
        }
        try out.print("\n", .{});
        try out.flush();
    }
    try out.print("\nTraining cells actually used (whole volumes):", .{});
    for (0..n_stacks) |si| {
        try out.print("\n- {s}:", .{sw_stacks[si].name});
        for (0..n_budgets) |bi| try out.print(" {d}", .{train_cells[si * n_budgets + bi]});
    }
    try out.print("\n", .{});
    if (!dry) {
        const old = try history.read(arena, io, history_path);
        try history.write(io, history_path, header, old, lines.written());
        try out.print("\nHistory: {s}\n", .{history_path});
    }
    try out.flush();
}

/// Trained on one stack, played on others with the same weights.
fn transferMode(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, dry: bool) !void {
    // A single board never shows the block a layer above or below: its
    // weights for those layers keep their starting values.
    const from = [_][3]u32{ .{ 4, 4, 4 }, .{ 8, 8, 8 }, .{ 2, 16, 16 }, .{ 1, 16, 32 } };
    const to = [_][3]u32{ .{ 4, 4, 4 }, .{ 8, 8, 8 }, .{ 16, 16, 16 }, .{ 4, 8, 16 } };
    const n_runs: usize = if (dry) 1 else 3;
    const n_steps: usize = if (dry) steps / 10 else steps;
    const budget = 4096;
    try out.print("# Trained on one stack, played on others (3D Life, 3x3x3 block of 16, {d} training cells, {d} steps)\n\nShare of test cells right / share of test volumes entirely right, mean of {d} runs.\n\n| trained on |", .{ budget, n_steps, n_runs });
    for (to) |t| try out.print(" played on {d}x{d}x{d} |", .{ t[0], t[1], t[2] });
    try out.print("\n| --- |", .{});
    for (to) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    try out.flush();
    // Test sets, one per target stack (own seed, apart from any training data).
    var tests: [to.len]ch.Set = undefined;
    for (&tests, to) |*t, v| t.* = try ch.make(gpa, .{ .kind = .volume, .level = 0, .vol = v, .rows = 1, .test_rows = @max(1, test_cells / 4 / cellsOf(v)), .seed = 999 });
    defer for (&tests) |*t| t.deinit(gpa);
    for (from) |fv| {
        var cells: [to.len]f64 = @splat(0);
        var whole: [to.len]f64 = @splat(0);
        for (0..n_runs) |ri| {
            const vols = budget / cellsOf(fv);
            var set = try ch.make(gpa, .{ .kind = .volume, .level = 0, .vol = fv, .rows = vols, .test_rows = 1, .seed = ri + 1 });
            defer set.deinit(gpa);
            var tr = try set.train(gpa, io, recipeFor(vols, cellsOf(fv), n_steps, ri), .{});
            defer tr.deinit(gpa);
            for (&tests, 0..) |*t, ti| {
                var moved = try tr.regrid(gpa, t.grid.?);
                defer moved.deinit(gpa);
                const sc = try ch.score(gpa, t, &moved);
                cells[ti] += sc.value;
                whole[ti] += sc.whole;
            }
        }
        const nr: f64 = @floatFromInt(n_runs);
        try out.print("| {d}x{d}x{d} |", .{ fv[0], fv[1], fv[2] });
        for (cells, whole) |c, wh| try out.print(" {d:.4} / {d:.3} |", .{ c / nr, wh / nr });
        try out.print("\n", .{});
        try out.flush();
    }
}
