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
//! Runs go to every CPU thread but one, plus one worker on the card
//! (whichever is free takes the next run; the table says how many ran
//! where). The card and CPU agree to rounding (src/vk_trainer.zig tests),
//! so a run's result does not depend on where it ran beyond that.
//!
//!   zig build blocksweep -Doptimize=ReleaseFast && zig-out/bin/blocksweep [size|batch]

const std = @import("std");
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

const Job = struct {
    io: std.Io,
    sets: []const ch.Set,
    runs: []const Run,
    results: []Result,
    next: std.atomic.Value(usize) = .init(0),
    /// Null: no card.
    dev: ?*zn.vulkan.Device,

    fn cpuWork(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        job.loop(.{});
    }

    fn cardWork(job: *Job) void {
        job.loop(.{ .backend = .vk, .device = job.dev });
    }

    fn loop(job: *Job, where: zn.recipe.Where) void {
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.runs.len) return;
            job.results[i] = job.one(job.runs[i], where) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    fn one(job: *Job, run: Run, where: zn.recipe.Where) !Result {
        const gpa = std.heap.smp_allocator;
        const set = &job.sets[run.problem];
        var tr = try set.train(gpa, job.io, recipeOf(run), where);
        defer tr.deinit(gpa);
        const sc = try ch.score(gpa, set, &tr);
        return .{ .cells = sc.value, .boards = sc.whole, .secs = tr.secs, .steps = tr.report.steps, .card = where.backend == .vk };
    }
};

/// Cost of a run, for scheduling the heaviest first: multiply-adds per
/// step on one board, times the boards it may see.
fn weight(run: Run) f64 {
    const r = recipeOf(run);
    const side: f64 = if (problems[run.problem].kind == .life) 16 else ch.rule_side;
    var w: f64 = 0;
    var cin: f64 = 1;
    for (r.blocks) |c| {
        w += 9 * cin * @as(f64, @floatFromInt(c));
        cin = @floatFromInt(c);
    }
    return (w + 2 * cin) * side * side * @as(f64, @floatFromInt(r.steps * r.batch));
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const only: ?Part = if (args.len > 1) std.meta.stringToEnum(Part, args[1]) orelse return error.UnknownPart else null;

    var runs: std.ArrayList(Run) = .empty;
    if (only != .batch) for (0..depths.len) |d| for (0..channels.len) |c| for (0..problems.len) |p| for (0..seeds) |s| {
        try runs.append(arena, .{ .part = .size, .a = d, .b = c, .problem = p, .seed = s });
    };
    if (only != .size) for (0..budgets.len) |bu| for (0..batches.len) |bi| for (0..problems.len) |p| for (0..seeds) |s| {
        try runs.append(arena, .{ .part = .batch, .a = bi, .b = bu, .problem = p, .seed = s });
    };
    std.mem.sort(Run, runs.items, {}, struct {
        fn gt(_: void, a: Run, b: Run) bool {
            return weight(a) > weight(b);
        }
    }.gt);

    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    var job: Job = .{ .io = init.io, .sets = sets, .runs = runs.items, .results = try arena.alloc(Result, runs.items.len), .dev = dev };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    // One core is left for the card's worker when there is a card.
    const cpu_workers: u32 = @intCast(@max(1, cores - 1 - @intFromBool(dev != null)));
    const pool = try zn.cpu.Pool.init(gpa, cpu_workers);
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    const card_thread: ?std.Thread = if (dev != null) try std.Thread.spawn(.{}, Job.cardWork, .{&job}) else null;
    pool.parallelFor(pool.workerCount(), &job, Job.cpuWork, 1);
    if (card_thread) |t| t.join();
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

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
        try out.print("\n## Batch at equal compute: blocks 16,16, at most {d} boards per run\n\nCell: cells right / boards right / mean steps run.\n\n| batch | max steps |", .{budget});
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
    var on_card: usize = 0;
    for (job.results) |r| on_card += @intFromBool(r.card);
    try out.print("\n{d} runs ({d} on the card), {d:.1} s wall on {d} CPU threads{s}\n", .{ runs.items.len, on_card, wall, pool.workerCount(), if (dev != null) " + the card" else "" });
    try out.flush();
}
