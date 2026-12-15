// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Blocks (conv layers) swept on grid rules: Life on 16x16 boards and three
//! neighbourhood rules on 10x10 (plus, wind, the reach-2 star), 3x3 patches,
//! 3 seeds. Every cell scored; cells right / boards entirely right.
//!
//! - size: channels 2..32 by blocks 1..3. A 3x3 block sees 3x3, two see
//!   5x5, three 7x7, so the star (reach 2) asks whether depth stands in
//!   for a bigger patch.
//! - batch: blocks 16,16 at batches 8..256 with equal compute: every run
//!   may see the same number of boards (8k, 32k, 128k: `budgets`), and
//!   checks for early stopping come after the same number of boards.
//!
//! Runs go through `zneuro.runner`: each setting's 3 seeds are one task,
//! placed by a trial; the card trains a task's seeds as one population,
//! CPU threads take single seeds, and they meet in the middle. A seed's
//! result does not depend on where it ran beyond the card's rounding.
//! `plain` turns populations off (every run alone, the card as one more
//! worker); `cpu` leaves the card out. Both are for timing the runner.
//!
//!   zig build neurons-blocksweep -Doptimize=ReleaseFast && zig-out/bin/blocksweep [size|batch] [--plain|--cpu]

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

const problems = [_]ch.Challenge{
    .{ .kind = .life, .level = 16, .test_rows = 1000 },
    .{ .kind = .rule, .level = 1, .test_rows = 1000 },
    .{ .kind = .rule, .level = 4, .test_rows = 1000 },
    .{ .kind = .rule, .level = 3, .test_rows = 1000 },
};
const problem_names = [_][]const u8{ "life 16x16", "plus", "wind", "star r2" };

const base: Recipe = .{ .steps = 4000, .batch = 64, .layers = &.{}, .patience = 20 };
const base_boards = base.steps * base.batch;
/// Boards a batch-sweep run may see. At the full base budget every batch
/// solved every rule (2026-11-25), so smaller budgets show which batch
/// learns fastest per board.
const budgets = [_]usize{ 8_000, 32_000, 128_000 };

const channels = [_]u32{ 2, 4, 8, 16, 32 };
const depths = [_]usize{ 1, 2, 3 };
const batches = [_]usize{ 8, 16, 32, 64, 128, 256 };
const seeds = 3;

/// blocks[d - 1][c]: d blocks of channels[c].
const stacks = blk: {
    var s: [depths.len][channels.len][3]u32 = undefined;
    for (0..depths.len) |d| for (channels, 0..) |c, ci| {
        s[d][ci] = @splat(c);
    };
    break :blk s;
};

const Part = enum { size, batch };
const Run = struct { part: Part, a: usize, b: usize, problem: usize, seed: usize };
const Result = struct { cells: f64 = std.math.nan(f64), boards: f64 = std.math.nan(f64), secs: f64 = 0, steps: usize = 0, card: bool = false };

fn recipeOf(run: Run) Recipe {
    var r = base;
    r.seed = 100 + run.seed;
    switch (run.part) {
        // a = depth index, b = channel index.
        .size => r.blocks = stacks[run.a][run.b][0..depths[run.a]],
        // a = batch index, b = budget index.
        .batch => {
            r.blocks = stacks[1][3][0..2];
            r.batch = batches[run.a];
            r.steps = budgets[run.b] / r.batch;
            r.check_every = @max(1, base.check_every * base.batch / r.batch);
        },
    }
    return r;
}

/// Scores each finished seed into its run's slot (task t, seed s is run
/// t * seeds + s).
const Scorer = struct {
    sets: []const ch.Set,
    runs: []const Run,
    results: []Result,

    fn done(ptr: *anyopaque, task: usize, seed: usize, tr: *const zn.recipe.Trained, on_card: bool) void {
        const sc: *Scorer = @ptrCast(@alignCast(ptr));
        const i = task * seeds + seed;
        const s = ch.score(std.heap.smp_allocator, &sc.sets[sc.runs[i].problem], tr) catch |err| {
            std.log.err("score run {d}: {t}", .{ i, err });
            return;
        };
        sc.results[i] = .{ .cells = s.value, .boards = s.whole, .secs = tr.secs, .steps = tr.report.best_step, .card = on_card };
    }
};

pub fn main(init: std.process.Init) !void {
    version.answer(init, "blocksweep");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var only: ?Part = null;
    // plain: every run alone, the card as one more worker (no populations);
    // cpu: no card at all. For measuring what the runner's grouping gains.
    var plain = false;
    var no_card = false;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--plain")) {
            plain = true;
        } else if (std.mem.eql(u8, arg, "--cpu")) {
            no_card = true;
        } else only = std.meta.stringToEnum(Part, arg) orelse return error.UnknownArgument;
    }

    // Runs task by task, seeds innermost: task t, seed s is run t * seeds + s.
    var runs: std.ArrayList(Run) = .empty;
    if (only != .batch) for (0..depths.len) |d| for (0..channels.len) |c| for (0..problems.len) |p| for (0..seeds) |s| {
        try runs.append(arena, .{ .part = .size, .a = d, .b = c, .problem = p, .seed = s });
    };
    if (only != .size) for (0..budgets.len) |bu| for (0..batches.len) |bi| for (0..problems.len) |p| for (0..seeds) |s| {
        try runs.append(arena, .{ .part = .batch, .a = bi, .b = bu, .problem = p, .seed = s });
    };

    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    const tasks = try arena.alloc(zn.runner.Task, runs.items.len / seeds);
    for (tasks, 0..) |*t, ti| {
        const run = runs.items[ti * seeds];
        const set = &sets[run.problem];
        var r = recipeOf(run);
        r.grid = set.grid;
        t.* = .{ .recipe = r, .loss = set.loss(), .raw = set.x, .y = set.y, .n_in = set.inputs, .n_out = set.outputs, .rows = set.challenge.rows, .seeds = seeds };
    }
    const dev: ?*zn.vulkan.Device = if (no_card) null else zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    var scorer: Scorer = .{ .sets = sets, .runs = runs.items, .results = try arena.alloc(Result, runs.items.len) };
    @memset(scorer.results, .{});
    const stats = try zn.runner.run(gpa, init.io, tasks, &scorer, Scorer.done, .{ .device = dev, .groups = !plain });
    const job = .{ .results = scorer.results };
    const wall = stats.wall_s;

    const Acc = struct { cells: f64 = 0, boards: f64 = 0, secs: f64 = 0, steps: f64 = 0, n: f64 = 0 };
    const find = struct {
        fn f(rs: []const Run, res: []const Result, part: Part, a: usize, b: usize, p: usize) Acc {
            var acc: Acc = .{};
            for (rs, res) |r, x| if (r.part == part and r.a == a and r.b == b and r.problem == p) {
                acc.cells += x.cells;
                acc.boards += x.boards;
                acc.secs += x.secs;
                acc.steps += @floatFromInt(x.steps);
                acc.n += 1;
            };
            return acc;
        }
    }.f;

    try out.print("# Block sweeps: grid rules\n\n3x3 patches, ReLU, Adam lr {d}, patience {d} checks; mean of {d} seeds; 1000 test boards each. Cell: cells right / boards entirely right.\n", .{ base.lr, base.patience, seeds });
    if (only != .batch) {
        try out.print("\n## Size: channels by blocks (batch {d}, at most {d} steps)\n\n| blocks | channels | knobs (life) |", .{ base.batch, base.steps });
        for (problem_names) |n| try out.print(" {s} |", .{n});
        try out.print(" s per run |\n| ---: | ---: | ---: |", .{});
        for (problems) |_| try out.print(" ---: |", .{});
        try out.print(" ---: |\n", .{});
        for (0..depths.len) |d| for (0..channels.len) |c| {
            var knobs: usize = 0;
            var cin: usize = 1;
            for (stacks[d][c][0..depths[d]]) |chn| {
                knobs += 9 * cin * chn + chn;
                cin = chn;
            }
            knobs += 2 * cin + 2;
            try out.print("| {d} | {d} | {d} |", .{ depths[d], channels[c], knobs });
            var secs: f64 = 0;
            for (0..problems.len) |p| {
                const acc = find(runs.items, job.results, .size, d, c, p);
                secs += acc.secs / acc.n;
                try out.print(" {d:.4} / {d:.3} |", .{ acc.cells / acc.n, acc.boards / acc.n });
            }
            try out.print(" {d:.1} |\n", .{secs / problems.len});
        };
    }
    if (only != .size) for (budgets, 0..) |budget, bu| {
        try out.print("\n## Batch at equal compute: blocks 16,16, at most {d} boards per run\n\nCell: cells right / boards right / mean best step.\n\n| batch | max steps |", .{budget});
        for (problem_names) |n| try out.print(" {s} |", .{n});
        try out.print(" s per run |\n| ---: | ---: |", .{});
        for (problems) |_| try out.print(" ---: |", .{});
        try out.print(" ---: |\n", .{});
        for (batches, 0..) |bt, bi| {
            try out.print("| {d} | {d} |", .{ bt, budget / bt });
            var secs: f64 = 0;
            for (0..problems.len) |p| {
                const acc = find(runs.items, job.results, .batch, bi, bu, p);
                secs += acc.secs / acc.n;
                try out.print(" {d:.4} / {d:.3} / {d:.0} |", .{ acc.cells / acc.n, acc.boards / acc.n, acc.steps / acc.n });
            }
            try out.print(" {d:.1} |\n", .{secs / problems.len});
        }
    };
    try out.print("\n{d} runs: {d} on the card in {d} populations, {d} on CPU threads ({d} failed); {d:.1} s wall, plus {d:.1} s of placement trials{s}\n", .{
        runs.items.len,                                                                    stats.card_runs, stats.card_groups, stats.cpu_runs, stats.failed, wall, stats.trial_s,
        if (plain) " (plain: every run alone)" else if (dev == null) " (no card)" else "",
    });
    try out.print("Ran out of work: CPU threads from {d:.1} s to {d:.1} s, the card at {d:.1} s\n", .{ stats.cpu_first_idle_s, stats.cpu_last_idle_s, stats.card_idle_s });
    try out.print("The card's thread: {d:.1} s in fit, {d:.1} s around it (setup), {d:.1} s scoring results; {d} backups of CPU runs, {d} finished first\n", .{ stats.card_fit_s, stats.card_setup_s, stats.card_done_s, stats.backups, stats.backups_won });
    try out.flush();
}
