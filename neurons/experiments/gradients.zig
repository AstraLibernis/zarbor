// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Each tool as a gradient, not a switch: one knob at a time swept over a
//! range of values from the baseline (ReLU 64,64, Adam lr 0.003, batch 64,
//! at most 30,000 steps, patience 20 as measured; the default is now 50),
//! against every challenge, 3 seeds.
//! Per knob, a table of values by problem, the best value per problem in
//! bold; then each problem's best value of every knob.
//!
//!   zig build gradients -Doptimize=ReleaseFast [-- KNOB]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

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

const base: Recipe = .{ .steps = 30_000, .batch = 64, .patience = 20 };

const Knob = struct {
    name: []const u8,
    values: []const f64,
    /// Names for the values, when they are choices rather than amounts.
    labels: ?[]const []const u8 = null,
    /// The baseline's value (marked in the table).
    at_base: f64,
    apply: *const fn (*Recipe, f64) void,
};

const widths = [_][8]u32{ @splat(16), @splat(32), @splat(64), @splat(128), @splat(256) };

fn setFourier(r: *Recipe, v: f64) void {
    r.fourier = @trunc(v);
}
fn setWidth(r: *Recipe, v: f64) void {
    const w: u32 = @trunc(v);
    r.layers = switch (w) {
        16 => widths[0][0..2],
        32 => widths[1][0..2],
        64 => widths[2][0..2],
        128 => widths[3][0..2],
        else => widths[4][0..2],
    };
}
fn setDepth(r: *Recipe, v: f64) void {
    const d: usize = @trunc(v);
    r.layers = widths[2][0..d];
}
fn setLr(r: *Recipe, v: f64) void {
    r.lr = @floatCast(v);
}
fn setDecay(r: *Recipe, v: f64) void {
    r.optimizer.weight_decay = @floatCast(v);
}
fn setDropout(r: *Recipe, v: f64) void {
    r.optimizer.dropout = @floatCast(v);
}
fn setEnsemble(r: *Recipe, v: f64) void {
    r.ensemble = @trunc(v);
}
fn setPatience(r: *Recipe, v: f64) void {
    r.patience = @trunc(v);
}
fn setBatch(r: *Recipe, v: f64) void {
    r.batch = @trunc(v);
}
/// The batch at equal compute: every run may see as many rows as the base
/// (30,000 steps of 64), and checks come after the same number of rows, so
/// patience means the same amount of data.
fn setBatchEqual(r: *Recipe, v: f64) void {
    r.batch = @trunc(v);
    r.steps = base.steps * base.batch / r.batch;
    r.check_every = @max(1, base.check_every * base.batch / r.batch);
}

/// Wall shapes: the same kind of layer, stacked in different profiles.
const shapes = [_][]const u32{
    &.{ 64, 64 },
    &.{ 96, 96, 96 },
    &.{ 256, 64, 16 },
    &.{ 16, 64, 256 },
    &.{ 32, 128, 32 },
    &.{ 128, 16, 128 },
    &.{ 128, 128, 128, 128 },
    &.{ 256, 128, 64, 32 },
};
const shape_names = [_][]const u8{
    "even 64,64 (base)",
    "even 96,96,96",
    "funnel 256,64,16",
    "widening 16,64,256",
    "diamond 32,128,32",
    "hourglass 128,16,128",
    "even 128x4",
    "funnel 256,128,64,32",
};
fn setShape(r: *Recipe, v: f64) void {
    const i: usize = @trunc(v);
    r.layers = shapes[i];
}

const knobs = [_]Knob{
    .{ .name = "fourier bands", .values = &.{ 0, 1, 2, 3, 4, 6, 8 }, .at_base = 0, .apply = setFourier },
    .{ .name = "width (2 layers)", .values = &.{ 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setWidth },
    .{ .name = "depth (width 64)", .values = &.{ 1, 2, 3, 4, 6 }, .at_base = 2, .apply = setDepth },
    .{ .name = "learning rate", .values = &.{ 0.0003, 0.001, 0.003, 0.01, 0.03 }, .at_base = 0.003, .apply = setLr },
    .{ .name = "weight decay", .values = &.{ 0, 0.01, 0.03, 0.1, 0.3, 1, 3 }, .at_base = 0, .apply = setDecay },
    .{ .name = "dropout", .values = &.{ 0, 0.05, 0.1, 0.2, 0.3, 0.5 }, .at_base = 0, .apply = setDropout },
    .{ .name = "ensemble", .values = &.{ 1, 2, 4, 8 }, .at_base = 1, .apply = setEnsemble },
    .{ .name = "patience (checks of 100 steps)", .values = &.{ 1, 3, 10, 20, 50 }, .at_base = 20, .apply = setPatience },
    .{ .name = "batch", .values = &.{ 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setBatch },
    .{ .name = "batch at equal compute", .values = &.{ 8, 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setBatchEqual },
    .{ .name = "layer shape", .values = &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, .labels = &shape_names, .at_base = -1, .apply = setShape },
};

const seeds = 3;

/// One run: knob, value, problem, seed.
const Run = struct { knob: usize, value: usize, problem: usize, seed: usize };
const Result = struct { value: f64 = std.math.nan(f64), secs: f64 = 0 };

const Job = struct {
    io: std.Io,
    sets: []const ch.Set,
    runs: []const Run,
    results: []Result,
    next: std.atomic.Value(usize) = .init(0),

    fn work(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.runs.len) return;
            job.results[i] = job.one(job.runs[i]) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    fn one(job: *Job, run: Run) !Result {
        const gpa = std.heap.smp_allocator;
        const set = &job.sets[run.problem];
        const k = knobs[run.knob];
        var r = base;
        k.apply(&r, k.values[run.value]);
        r.seed = 100 + run.seed;
        var tr = try set.train(gpa, job.io, r, .{});
        defer tr.deinit(gpa);
        const sc = try ch.score(gpa, set, &tr);
        return .{ .value = if (set.challenge.kind == .maze) sc.pixels else sc.value, .secs = tr.secs };
    }
};

/// Cost of a run, for scheduling the heaviest first.
fn weight(run: Run) f64 {
    const k = knobs[run.knob];
    var r = base;
    k.apply(&r, k.values[run.value]);
    var w: f64 = 0;
    var prev: f64 = @floatFromInt(ch.inputsOf(problems[run.problem]) * (1 + 2 * r.fourier));
    for (r.layers) |l| {
        w += prev * @as(f64, @floatFromInt(l));
        prev = @floatFromInt(l);
    }
    return w * @as(f64, @floatFromInt(r.ensemble * r.batch));
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const only: ?[]const u8 = if (args.len > 1) args[1] else null;

    var runs: std.ArrayList(Run) = .empty;
    for (knobs, 0..) |k, ki| {
        if (only) |o| if (std.mem.find(u8, k.name, o) == null) continue;
        for (0..k.values.len) |vi| for (0..problems.len) |pi| for (0..seeds) |s| {
            try runs.append(arena, .{ .knob = ki, .value = vi, .problem = pi, .seed = s });
        };
    }
    std.mem.sort(Run, runs.items, {}, struct {
        fn gt(_: void, a: Run, b: Run) bool {
            return weight(a) > weight(b);
        }
    }.gt);

    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    var job: Job = .{ .io = init.io, .sets = sets, .runs = runs.items, .results = try arena.alloc(Result, runs.items.len) };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

    // Means by [knob][value][problem].
    const Cell = struct { sum: f64 = 0, n: usize = 0, secs: f64 = 0 };
    var cells: [knobs.len][8][problems.len]Cell = @splat(@splat(@splat(.{})));
    for (runs.items, job.results) |run, res| {
        const c = &cells[run.knob][run.value][run.problem];
        c.sum += res.value;
        c.secs += res.secs;
        c.n += 1;
    }
    const mean = struct {
        fn f(c: Cell) f64 {
            return c.sum / @as(f64, @floatFromInt(c.n));
        }
    }.f;

    try out.print("# Gradients: each tool swept against every problem\n\nspirals = share right, maze = pixel centres right (higher is better); galaxy, noisy, smooth = error share (lower). Mean of {d} seeds. Bold: the best value for that problem; (base): the baseline's value.\n", .{seeds});
    var best: [knobs.len][problems.len]usize = undefined;
    for (knobs, 0..) |k, ki| {
        if (cells[ki][0][0].n == 0) continue;
        for (0..problems.len) |pi| {
            var b: usize = 0;
            for (0..k.values.len) |vi| {
                const better = if (problems[pi].kind.classifies()) mean(cells[ki][vi][pi]) > mean(cells[ki][b][pi]) else mean(cells[ki][vi][pi]) < mean(cells[ki][b][pi]);
                if (better) b = vi;
            }
            best[ki][pi] = b;
        }
        try out.print("\n## {s}\n\n| value |", .{k.name});
        for (problems) |p| try out.print(" {t} {d} |", .{ p.kind, p.level });
        try out.print(" s per run |\n| ---: |", .{});
        for (problems) |_| try out.print(" ---: |", .{});
        try out.print(" ---: |\n", .{});
        for (k.values, 0..) |v, vi| {
            if (k.labels) |l| try out.print("| {s} |", .{l[vi]}) else try out.print("| {d}{s} |", .{ v, if (v == k.at_base) " (base)" else "" });
            var secs: f64 = 0;
            for (0..problems.len) |pi| {
                const c = cells[ki][vi][pi];
                secs += c.secs / @as(f64, @floatFromInt(c.n));
                if (best[ki][pi] == vi) try out.print(" **{d:.4}** |", .{mean(c)}) else try out.print(" {d:.4} |", .{mean(c)});
            }
            try out.print(" {d:.1} |\n", .{secs / problems.len});
        }
    }

    try out.print("\n## Best value of each knob, per problem\n\n| knob |", .{});
    for (problems) |p| try out.print(" {t} {d} |", .{ p.kind, p.level });
    try out.print("\n| --- |", .{});
    for (problems) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (knobs, 0..) |k, ki| {
        if (cells[ki][0][0].n == 0) continue;
        try out.print("| {s} |", .{k.name});
        for (0..problems.len) |pi| {
            if (k.labels) |l| try out.print(" {s} |", .{l[best[ki][pi]]}) else try out.print(" {d} |", .{k.values[best[ki][pi]]});
        }
        try out.print("\n", .{});
    }
    try out.print("\n{d} runs, {d:.1} s wall on {d} threads\n", .{ runs.items.len, wall, pool.workerCount() });
    try out.flush();
}
