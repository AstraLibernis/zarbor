// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The challenge ladders (src/challenges.zig) against a grid of recipes
//! (src/recipe.zig): every setting on every level, a few seeds, in
//! parallel, one thread per run. The library holds the problems, the
//! scores and the training; this file only chooses what to compare.
//!
//!   zig build shapes -Doptimize=ReleaseFast [-- FIRST_SETTING]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Allocator = std.mem.Allocator;

const problems = [_]ch.Challenge{
    .{ .kind = .spirals, .level = 2 },
    .{ .kind = .spirals, .level = 3 },
    .{ .kind = .spirals, .level = 5 },
    .{ .kind = .spirals, .level = 8 },
    .{ .kind = .maze, .level = 4 },
    .{ .kind = .maze, .level = 8 },
    .{ .kind = .maze, .level = 16 },
    .{ .kind = .maze, .level = 32 },
    .{ .kind = .galaxy, .level = 1 },
    .{ .kind = .galaxy, .level = 2 },
    .{ .kind = .galaxy, .level = 4 },
    .{ .kind = .galaxy, .level = 8 },
};

const Setting = struct { name: []const u8, recipe: zn.recipe.Recipe };
const deep: []const u32 = &.{ 128, 128, 128 };
const wide: []const u32 = &.{ 256, 256, 256, 256 };
// Patience pinned at 20, as the recorded tables were measured (default now 50).
const base: zn.recipe.Recipe = .{ .steps = 30_000, .batch = 64, .patience = 20 };

fn with(comptime changes: anytype) zn.recipe.Recipe {
    var r = base;
    inline for (@typeInfo(@TypeOf(changes)).@"struct".field_names) |name| @field(r, name) = @field(changes, name);
    return r;
}

const cosine: zn.fit.Schedule = .{ .cosine = .{} };
const settings = [_]Setting{
    .{ .name = "relu 64,64", .recipe = base },
    .{ .name = "relu 128x3", .recipe = with(.{ .layers = deep }) },
    .{ .name = "relu 128x3 + cosine", .recipe = with(.{ .layers = deep, .schedule = cosine }) },
    .{ .name = "softplus 128x3 + cosine", .recipe = with(.{ .layers = deep, .schedule = cosine, .act = .softplus }) },
    .{ .name = "relu 256x4 + cosine", .recipe = with(.{ .layers = wide, .schedule = cosine }) },
    .{ .name = "fourier 6 + relu 128x3 + cosine", .recipe = with(.{ .layers = deep, .schedule = cosine, .fourier = 6 }) },
    .{ .name = "fourier 8 + relu 256x4 + cosine", .recipe = with(.{ .layers = wide, .schedule = cosine, .fourier = 8 }) },
};

const seeds = 3;

const Result = struct { score: ch.Score = .{ .value = std.math.nan(f64) }, secs: f64 = 0 };

const Job = struct {
    io: std.Io,
    sets: []const ch.Set,
    results: []Result,
    from: usize,
    next: std.atomic.Value(usize) = .init(0),

    fn total(_: *const Job) usize {
        return problems.len * settings.len * seeds;
    }

    fn work(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.total()) return;
            if ((i / seeds) % settings.len < job.from) continue;
            job.results[i] = job.one(i) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    fn one(job: *Job, i: usize) !Result {
        const gpa = std.heap.smp_allocator;
        const set = &job.sets[i / (settings.len * seeds)];
        var r = settings[(i / seeds) % settings.len].recipe;
        r.seed = 100 + i % seeds;
        var tr = try set.train(gpa, job.io, r, .{});
        defer tr.deinit(gpa);
        return .{ .score = try ch.score(gpa, set, &tr), .secs = tr.secs };
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const from: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 0;

    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    var job: Job = .{ .io = init.io, .sets = sets, .results = try arena.alloc(Result, problems.len * settings.len * seeds), .from = from };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

    var pi: usize = 0;
    while (pi < problems.len) {
        const kind = problems[pi].kind;
        var end = pi;
        while (end < problems.len and problems[end].kind == kind) end += 1;
        const what = switch (kind) {
            .spirals => "test share right, by arms (chance = 1/arms)",
            .maze => "test share right / pixel centres right / redrawn exactly, by cells per side",
            .galaxy => "share of the variance explained (1 is perfect), by windings x 2",
            // This experiment ladders the three pictures only (`problems`);
            // the other kinds have their own tools (matrix, blocksweep, patches).
            .noisy, .smooth, .life, .rule, .tictactoe, .brackets, .connect, .parity, .sorting => unreachable,
        };
        try out.print("\n## {t}: {s}\n\n| setting |", .{ kind, what });
        for (problems[pi..end]) |p| try out.print(" {d} |", .{p.level});
        try out.print(" s per run |\n| --- |", .{});
        for (problems[pi..end]) |_| try out.print(" ---: |", .{});
        try out.print(" ---: |\n", .{});
        for (settings[from..], from..) |st, k| {
            try out.print("| {s} |", .{st.name});
            var secs: f64 = 0;
            for (pi..end) |q| {
                const rs = job.results[(q * settings.len + k) * seeds ..][0..seeds];
                var sum: f64 = 0;
                var pix: f64 = 0;
                var redrawn: usize = 0;
                for (rs) |r| {
                    sum += r.score.value;
                    pix += r.score.pixels;
                    redrawn += @intFromBool(r.score.redrawn);
                    secs += r.secs;
                }
                if (kind == .maze) {
                    try out.print(" {d:.3} / {d:.3} / {d}of{d} |", .{ sum / seeds, pix / seeds, redrawn, seeds });
                } else try out.print(" {d:.4} |", .{sum / seeds});
            }
            try out.print(" {d:.1} |\n", .{secs / @as(f64, @floatFromInt((end - pi) * seeds))});
        }
        pi = end;
    }
    try out.print("\n{d} runs, {d:.1} s wall on {d} threads; {d} seeds\n", .{ job.total(), wall, pool.workerCount(), seeds });
    try out.flush();
}
