// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What helps what: every challenge (src/challenges.zig) against every
//! option zneuro has, one change from the baseline at a time, 3 seeds, all
//! through the one training path (src/recipe.zig). Each cell is marked
//! against the baseline on that problem:
//!
//!   ++  better by more than twice the combined spread of the two means
//!   --  worse by as much
//!   (blank) no clear difference
//!
//! Then, per option, the problems it helps and hurts, and per problem the
//! best option.
//!
//!   zig build matrix -Doptimize=ReleaseFast

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;

const problems = [_]ch.Challenge{
    .{ .kind = .spirals, .level = 3 },
    .{ .kind = .spirals, .level = 8 },
    .{ .kind = .maze, .level = 8 },
    .{ .kind = .maze, .level = 16 },
    .{ .kind = .galaxy, .level = 2 },
    .{ .kind = .galaxy, .level = 8 },
    .{ .kind = .noisy, .level = 3 },
    .{ .kind = .smooth, .level = 20 },
};

const Setting = struct { name: []const u8, recipe: zn.recipe.Recipe };
// Patience pinned at 20, as the recorded table was measured (default now 50).
const base: zn.recipe.Recipe = .{ .steps = 30_000, .batch = 64, .patience = 20 };

fn with(comptime changes: anytype) zn.recipe.Recipe {
    var r = base;
    inline for (@typeInfo(@TypeOf(changes)).@"struct".field_names) |name| @field(r, name) = @field(changes, name);
    return r;
}

const cosine: zn.fit.Schedule = .{ .cosine = .{} };
const Opt = zn.spec.Optimizer;
const Layers = []const u32;
const settings = [_]Setting{
    .{ .name = "baseline: relu 64,64, adam lr 0.003", .recipe = base },
    // Activations
    .{ .name = "tanh", .recipe = with(.{ .act = .tanh }) },
    .{ .name = "leaky_relu", .recipe = with(.{ .act = .leaky_relu }) },
    .{ .name = "sigmoid", .recipe = with(.{ .act = .sigmoid }) },
    .{ .name = "softplus", .recipe = with(.{ .act = .softplus }) },
    .{ .name = "elu", .recipe = with(.{ .act = .elu }) },
    // Shape
    .{ .name = "deeper: 128x3", .recipe = with(.{ .layers = &.{ 128, 128, 128 } }) },
    .{ .name = "wider and deeper: 256x4", .recipe = with(.{ .layers = &.{ 256, 256, 256, 256 } }) },
    // Rate and optimiser
    .{ .name = "lr 0.001", .recipe = with(.{ .lr = 0.001 }) },
    .{ .name = "lr 0.01", .recipe = with(.{ .lr = 0.01 }) },
    .{ .name = "momentum, lr 0.03", .recipe = with(.{ .lr = 0.03, .optimizer = Opt{ .method = .momentum } }) },
    .{ .name = "cosine schedule", .recipe = with(.{ .schedule = cosine }) },
    .{ .name = "step schedule x0.5 / 5000", .recipe = with(.{ .schedule = zn.fit.Schedule{ .step = .{ .every = 5000 } } }) },
    // Regularisation and stopping
    .{ .name = "weight decay 0.1", .recipe = with(.{ .optimizer = Opt{ .weight_decay = 0.1 } }) },
    .{ .name = "weight decay 1", .recipe = with(.{ .optimizer = Opt{ .weight_decay = 1 } }) },
    .{ .name = "dropout 0.1", .recipe = with(.{ .optimizer = Opt{ .dropout = 0.1 } }) },
    .{ .name = "no early stopping", .recipe = with(.{ .holdout = 0 }) },
    .{ .name = "patience 3 (old default)", .recipe = with(.{ .patience = 3 }) },
    // Inputs and averaging
    .{ .name = "fourier 3", .recipe = with(.{ .fourier = 3 }) },
    .{ .name = "fourier 6", .recipe = with(.{ .fourier = 6 }) },
    .{ .name = "ensemble of 4", .recipe = with(.{ .ensemble = 4 }) },
    // The measured best mix for pictures
    .{ .name = "mix: fourier 6 + 128x3 + cosine", .recipe = with(.{ .fourier = 6, .layers = &.{ 128, 128, 128 }, .schedule = cosine }) },
};

const seeds = 3;

const Result = struct { value: f64 = std.math.nan(f64), secs: f64 = 0 };

const Job = struct {
    io: std.Io,
    sets: []const ch.Set,
    results: []Result,
    next: std.atomic.Value(usize) = .init(0),

    fn total(_: *const Job) usize {
        return problems.len * settings.len * seeds;
    }

    fn work(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        while (true) {
            // Heaviest first (wide nets, ensembles) keeps the threads busy
            // to the end: walk the runs from the last setting back.
            const n = job.next.fetchAdd(1, .monotonic);
            if (n >= job.total()) return;
            const i = job.total() - 1 - n;
            job.results[i] = job.one(i) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    /// Run i: problem, then setting, then seed.
    fn one(job: *Job, i: usize) !Result {
        const gpa = std.heap.smp_allocator;
        const set = &job.sets[i / (settings.len * seeds)];
        var r = settings[(i / seeds) % settings.len].recipe;
        r.seed = 100 + i % seeds;
        var tr = try set.train(gpa, job.io, r, .{});
        defer tr.deinit(gpa);
        const sc = try ch.score(gpa, set, &tr);
        // Mazes are scored by pixels redrawn, the stricter of the two.
        return .{ .value = if (set.challenge.kind == .maze) sc.pixels else sc.value, .secs = tr.secs };
    }
};

const Stat = struct { mean: f64, sd: f64, secs: f64 };

fn stat(rs: []const Result) Stat {
    var sum: f64 = 0;
    var secs: f64 = 0;
    for (rs) |r| {
        sum += r.value;
        secs += r.secs;
    }
    const n: f64 = @floatFromInt(rs.len);
    const mean = sum / n;
    var v: f64 = 0;
    for (rs) |r| v += (r.value - mean) * (r.value - mean);
    return .{ .mean = mean, .sd = @sqrt(v / (n - 1)), .secs = secs / n };
}

const Mark = enum { better, worse, same };

fn compare(p: ch.Challenge, s: Stat, b: Stat) Mark {
    const n: f64 = seeds;
    const spread = 2 * @sqrt((s.sd * s.sd + b.sd * b.sd) / n);
    const gain = if (p.kind.classifies()) s.mean - b.mean else b.mean - s.mean;
    // Also ignore changes under 1% of the baseline's value.
    const floor = 0.01 * @abs(b.mean);
    if (gain > spread and gain > floor) return .better;
    if (-gain > spread and -gain > floor) return .worse;
    return .same;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;

    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    var job: Job = .{ .io = init.io, .sets = sets, .results = try arena.alloc(Result, problems.len * settings.len * seeds) };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

    var stats: [problems.len][settings.len]Stat = undefined;
    var marks: [problems.len][settings.len]Mark = undefined;
    for (0..problems.len) |p| for (0..settings.len) |k| {
        stats[p][k] = stat(job.results[(p * settings.len + k) * seeds ..][0..seeds]);
    };
    for (0..problems.len) |p| for (0..settings.len) |k| {
        marks[p][k] = compare(problems[p], stats[p][k], stats[p][0]);
    };

    try out.print("# What helps what\n\nScores: spirals = share right (higher is better); maze = pixel centres right (higher); galaxy, noisy, smooth = error as a share of the variance (lower). Mean of {d} seeds; ++ / -- = better / worse than the baseline beyond twice the combined spread.\n\n| setting |", .{seeds});
    for (problems) |p| try out.print(" {t} {d} |", .{ p.kind, p.level });
    try out.print(" s per run |\n| --- |", .{});
    for (problems) |_| try out.print(" ---: |", .{});
    try out.print(" ---: |\n", .{});
    for (settings, 0..) |st, k| {
        try out.print("| {s} |", .{st.name});
        var secs: f64 = 0;
        for (0..problems.len) |p| {
            const s = stats[p][k];
            secs += s.secs;
            const m = switch (marks[p][k]) {
                .better => " ++",
                .worse => " --",
                .same => "",
            };
            if (problems[p].kind.classifies()) try out.print(" {d:.4}{s} |", .{ s.mean, m }) else try out.print(" {d:.4}{s} |", .{ s.mean, m });
        }
        try out.print(" {d:.1} |\n", .{secs / problems.len});
    }

    try out.print("\n## Per option: where it helps and where it hurts\n\n| setting | helps | hurts |\n| --- | --- | --- |\n", .{});
    for (settings[1..], 1..) |st, k| {
        try out.print("| {s} |", .{st.name});
        for ([_]Mark{ .better, .worse }) |want| {
            var any = false;
            for (problems, 0..) |p, pi| if (marks[pi][k] == want) {
                try out.print("{s}{t} {d}", .{ if (any) ", " else " ", p.kind, p.level });
                any = true;
            };
            try out.print(" |", .{});
        }
        try out.print("\n", .{});
    }

    try out.print("\n## Per problem: the best option\n\n| problem | baseline | best | by |\n| --- | ---: | ---: | --- |\n", .{});
    for (problems, 0..) |p, pi| {
        var best: usize = 0;
        for (0..settings.len) |k| {
            const better = if (p.kind.classifies()) stats[pi][k].mean > stats[pi][best].mean else stats[pi][k].mean < stats[pi][best].mean;
            if (better) best = k;
        }
        try out.print("| {t} {d} | {d:.4} | {d:.4} | {s} |\n", .{ p.kind, p.level, stats[pi][0].mean, stats[pi][best].mean, settings[best].name });
    }
    try out.print("\n{d} runs, {d:.1} s wall on {d} threads\n", .{ job.total(), wall, pool.workerCount() });
    try out.flush();
}
