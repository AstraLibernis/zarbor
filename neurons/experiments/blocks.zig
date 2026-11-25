// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Walls (dense layers) against blocks (conv layers) on the Game of Life
//! (src/challenges.zig): one generation, n × n boards, every cell scored,
//! and the share of boards entirely right. Three questions:
//!
//! 1. Board size: does each kind keep up as boards grow (8, 16, 32)?
//! 2. Data: how many example boards does each need?
//! 3. Transfer: a block network trained on 8 × 8, played on bigger boards
//!    with the same weights (`Trained.regrid`). Walls cannot do this: their
//!    weights are tied to the board size.
//!
//!   zig build blocks -Doptimize=ReleaseFast

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

const Setting = struct { name: []const u8, recipe: Recipe };
const budget: Recipe = .{ .steps = 4000, .batch = 64, .layers = &.{} };

fn with(comptime changes: anytype) Recipe {
    var r = budget;
    inline for (@typeInfo(@TypeOf(changes)).@"struct".field_names) |name| @field(r, name) = @field(changes, name);
    return r;
}

const settings = [_]Setting{
    .{ .name = "walls 256,256", .recipe = with(.{ .layers = @as([]const u32, &.{ 256, 256 }) }) },
    .{ .name = "walls 1024,1024", .recipe = with(.{ .layers = @as([]const u32, &.{ 1024, 1024 }) }) },
    .{ .name = "one block of 16", .recipe = with(.{ .blocks = @as([]const u32, &.{16}) }) },
    .{ .name = "blocks 16,16", .recipe = with(.{ .blocks = @as([]const u32, &.{ 16, 16 }) }) },
};
const sizes = [_]u32{ 8, 16, 32 };
const data_rows = [_]usize{ 30, 100, 300, 1000, 3000 };
const data_settings = [_]usize{ 1, 2 }; // walls 1024,1024 and one block
const transfer_sizes = [_]u32{ 8, 16, 32, 64 };
const seeds = 3;

const Run = struct {
    part: enum { size, data },
    setting: usize,
    /// size: board side; data: training rows.
    arg: usize,
    seed: usize,
};
const Result = struct { cells: f64 = std.math.nan(f64), boards: f64 = std.math.nan(f64), secs: f64 = 0, knobs: usize = 0 };

const Job = struct {
    io: std.Io,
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
        const c: ch.Challenge = switch (run.part) {
            .size => .{ .kind = .life, .level = @intCast(run.arg), .test_rows = 1000 },
            .data => .{ .kind = .life, .level = 8, .rows = run.arg, .test_rows = 1000 },
        };
        var set = try ch.make(gpa, c);
        defer set.deinit(gpa);
        var r = settings[run.setting].recipe;
        r.seed = 100 + run.seed;
        // Few rows: hold back at least one, and train on the rest.
        if (run.part == .data and run.arg < 100) r.holdout = 0.2;
        var tr = try set.train(gpa, job.io, r, .{});
        defer tr.deinit(gpa);
        const sc = try ch.score(gpa, &set, &tr);
        return .{ .cells = sc.value, .boards = sc.whole, .secs = tr.secs, .knobs = tr.spec.paramCount() };
    }
};

fn weight(run: Run) f64 {
    const r = settings[run.setting].recipe;
    const side: f64 = if (run.part == .size) @floatFromInt(run.arg) else 8;
    var w: f64 = side * side;
    for (r.layers) |l| w *= @floatFromInt(l);
    for (r.blocks) |b| w *= side * side * @as(f64, @floatFromInt(b));
    return w;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;

    var runs: std.ArrayList(Run) = .empty;
    for (0..settings.len) |s| for (sizes) |n| for (0..seeds) |sd| {
        try runs.append(arena, .{ .part = .size, .setting = s, .arg = n, .seed = sd });
    };
    for (data_settings) |s| for (data_rows) |rows| for (0..seeds) |sd| {
        try runs.append(arena, .{ .part = .data, .setting = s, .arg = rows, .seed = sd });
    };
    // Heaviest first, so the long runs do not finish last on one thread.
    std.mem.sort(Run, runs.items, {}, struct {
        fn gt(_: void, a: Run, b: Run) bool {
            return weight(a) > weight(b);
        }
    }.gt);
    var job: Job = .{ .io = init.io, .runs = runs.items, .results = try arena.alloc(Result, runs.items.len) };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);

    const Acc = struct { cells: f64 = 0, boards: f64 = 0, secs: f64 = 0, knobs: usize = 0, n: f64 = 0 };
    const find = struct {
        fn f(rs: []const Run, res: []const Result, part: @TypeOf(rs[0].part), s: usize, arg: usize) Acc {
            var a: Acc = .{};
            for (rs, res) |r, x| if (r.part == part and r.setting == s and r.arg == arg) {
                a.cells += x.cells;
                a.boards += x.boards;
                a.secs += x.secs;
                a.knobs = x.knobs;
                a.n += 1;
            };
            return a;
        }
    }.f;

    try out.print("# Walls against blocks: the Game of Life\n\nOne generation, 1000 test boards; at most {d} steps of {d} boards; mean of {d} seeds. Each cell: cells right / boards entirely right.\n\n## 1. Board size (20,000 training boards)\n\n| network |", .{ budget.steps, budget.batch, seeds });
    for (sizes) |n| try out.print(" {d}x{d}: knobs | cells / boards | s |", .{ n, n });
    try out.print("\n| --- |", .{});
    for (sizes) |_| try out.print(" ---: | ---: | ---: |", .{});
    try out.print("\n", .{});
    for (settings, 0..) |st, s| {
        try out.print("| {s} |", .{st.name});
        for (sizes) |n| {
            const a = find(runs.items, job.results, .size, s, n);
            try out.print(" {d} | {d:.4} / {d:.3} | {d:.1} |", .{ a.knobs, a.cells / a.n, a.boards / a.n, a.secs / a.n });
        }
        try out.print("\n", .{});
    }

    try out.print("\n## 2. Data: training boards needed (8x8)\n\n| network |", .{});
    for (data_rows) |rw| try out.print(" {d} boards |", .{rw});
    try out.print("\n| --- |", .{});
    for (data_rows) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (data_settings) |s| {
        try out.print("| {s} |", .{settings[s].name});
        for (data_rows) |rw| {
            const a = find(runs.items, job.results, .data, s, rw);
            try out.print(" {d:.4} / {d:.3} |", .{ a.cells / a.n, a.boards / a.n });
        }
        try out.print("\n", .{});
    }

    // 3. Transfer: one block trained on 8x8 per seed, played on bigger boards.
    try out.print("\n## 3. Transfer: one block of 16, trained on 8x8, played on bigger boards with the same weights\n\n| seed |", .{});
    for (transfer_sizes) |n| try out.print(" {d}x{d} |", .{ n, n });
    try out.print("\n| --- |", .{});
    for (transfer_sizes) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (0..seeds) |sd| {
        var small = try ch.make(gpa, .{ .kind = .life, .level = 8 });
        defer small.deinit(gpa);
        var r = settings[2].recipe;
        r.seed = 100 + sd;
        var tr = try small.train(gpa, init.io, r, .{ .pool = pool });
        defer tr.deinit(gpa);
        try out.print("| {d} |", .{sd});
        for (transfer_sizes) |n| {
            var big = try ch.make(gpa, .{ .kind = .life, .level = n, .rows = 1, .test_rows = 500, .seed = 7 });
            defer big.deinit(gpa);
            var moved = try tr.regrid(gpa, big.grid.?);
            defer moved.deinit(gpa);
            const sc = try ch.score(gpa, &big, &moved);
            try out.print(" {d:.4} / {d:.3} |", .{ sc.value, sc.whole });
        }
        try out.print("\n", .{});
    }
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;
    try out.print("\n{d} runs plus the transfers, {d:.1} s wall on {d} threads\n", .{ runs.items.len, wall, pool.workerCount() });
    try out.flush();
}
