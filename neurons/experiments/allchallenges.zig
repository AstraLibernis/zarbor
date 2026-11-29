// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Every challenge (src/challenges.zig) at a few levels, each with three
//! settings, 3 seeds, all through `challenges.runMany` (the runner: every
//! CPU thread and the card, placed by trial):
//!
//!   before  the which-option guide before the speed x accuracy map
//!   fast    the fastest setting whose error is near the best's, timed
//!           where it runs here (gradients combo fronts are CPU-only: on
//!           the card an ensemble trains as one population, nearly free).
//!           The first picks (2026-11-25) failed that test on galaxy 8
//!           (64x2: 4.6x the error) and on boards (4,4 blocks lost the x
//!           and star rules), so those keep the old setting.
//!   best    the most accurate setting measured
//!
//! Each setting runs as its own pass, so each has its own wall time. One
//! table: score and seconds per run for each; results go to
//! docs/history/allchallenges.tsv. `cpu` runs without the card.
//!
//! Every job is pinned (runner.Task.on), so its seconds compare across
//! runs: boards on the card (the guide's `--backend vk`; one population of
//! all seeds, so seconds are that population's), everything else on CPU
//! threads (the guide's times: one seed on a thread, all threads busy).
//! Before 2026-11-29 the runner placed each job by a noisy trial, and the
//! same board setting read 0.3 s on the card or 5 s on a CPU thread.
//!
//!   zig build allchallenges -Doptimize=ReleaseFast && zig-out/bin/allchallenges [cpu]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const history_path = "docs/history/allchallenges.tsv";
const header = "date\tcommit\tdirty\tchallenge\tvariant\tsetting\tseeds\tscore\tworst\tboards_right\tsecs\twall\ton\n";
/// The header before the `on` column; rows under it were placed by trial.
const header_v1 = "date\tcommit\tdirty\tchallenge\tvariant\tsetting\tseeds\tscore\tworst\tboards_right\tsecs\twall\n";

/// Where a job trains: boards on the card, the rest on CPU threads; all on
/// CPU threads without a card.
fn pinFor(c: ch.Challenge, card: bool) zn.runner.Pin {
    if (!card) return .cpu;
    return switch (c.kind) {
        .life, .rule => .card,
        else => .cpu,
    };
}

/// Old rows under the v1 header get `on` = auto (placed by trial).
fn upgrade(arena: std.mem.Allocator, old: []const u8) ![]const u8 {
    if (!std.mem.startsWith(u8, old, header_v1)) return old;
    var w: std.Io.Writer.Allocating = .init(arena);
    try w.writer.writeAll(header);
    var it = std.mem.splitScalar(u8, old[header_v1.len..], '\n');
    while (it.next()) |line| if (line.len > 0) try w.writer.print("{s}\tauto\n", .{line});
    return w.written();
}

test "old history rows are marked as placed by trial" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try upgrade(arena.allocator(), header_v1 ++ "a\tb\n" ++ "c\td\n");
    try std.testing.expectEqualStrings(header ++ "a\tb\tauto\n" ++ "c\td\tauto\n", got);
    try std.testing.expectEqualStrings(header ++ "x\n", try upgrade(arena.allocator(), header ++ "x\n"));
}

const two64: []const u32 = &.{ 64, 64 };
const one64: []const u32 = &.{64};
const deep3: []const u32 = &.{ 128, 128, 128 };
const deep4: []const u32 = &.{ 128, 128, 128, 128 };
const cosine: zn.fit.Schedule = .{ .cosine = .{} };

const Setting = struct { label: []const u8, recipe: Recipe };
const Item = struct { name: []const u8, challenge: ch.Challenge, before: Setting, fast: Setting, best: Setting };

/// Life and rule boards: 1000 test boards; the rest: 5000 test rows.
fn board(kind: ch.Kind, level: u32) ch.Challenge {
    return .{ .kind = kind, .level = level, .test_rows = 1000 };
}

const base: Recipe = .{ .steps = 30_000, .batch = 64 };
fn with(comptime f: fn (*Recipe) void) Recipe {
    var r = base;
    f(&r);
    return r;
}

// Sharp classes.
const sharp_before: Setting = .{ .label = "defaults (ReLU 64,64)", .recipe = base };
const sharp_fast: Setting = .{ .label = "fourier 3", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
    }
}.f) };
const sharp_best: Setting = .{ .label = "fourier 3, patience 50", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
        r.patience = 50;
    }
}.f) };
// Fine detail.
const fine_before: Setting = .{ .label = "fourier 3, 128x3, cosine", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
        r.layers = deep3;
        r.schedule = cosine;
    }
}.f) };
const fine_fast: Setting = .{ .label = "fourier 3, 64x2, cosine", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
        r.schedule = cosine;
    }
}.f) };
const fine_fast_p50: Setting = .{ .label = "fourier 3, 64x2, cosine, patience 50", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
        r.schedule = cosine;
        r.patience = 50;
    }
}.f) };
const fine_best: Setting = .{ .label = "fourier 3, 128x4, cosine, patience 50", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.fourier = 3;
        r.layers = deep4;
        r.schedule = cosine;
        r.patience = 50;
    }
}.f) };
// Few noisy rows. Not with weight decay 1: sigmoid and decay together
// collapse (docs/PLAN.md "Every challenge").
const noisy_before: Setting = .{ .label = "sigmoid, ensemble 4", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.act = .sigmoid;
        r.ensemble = 4;
    }
}.f) };
const noisy_fast: Setting = .{ .label = "softplus, one layer of 64", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.act = .softplus;
        r.layers = one64;
    }
}.f) };
const noisy_best: Setting = .{ .label = "sigmoid, ensemble 4, one layer of 64", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.act = .sigmoid;
        r.ensemble = 4;
        r.layers = one64;
    }
}.f) };
// A smooth formula, many clean rows.
const smooth_before: Setting = .{ .label = "softplus, fourier 3, ensemble 4", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.act = .softplus;
        r.fourier = 3;
        r.ensemble = 4;
    }
}.f) };
const smooth_fast: Setting = .{ .label = "defaults (ReLU 64,64)", .recipe = base };
const smooth_best: Setting = .{ .label = "softplus, fourier 3, ensemble 4, patience 50", .recipe = with(struct {
    fn f(r: *Recipe) void {
        r.act = .softplus;
        r.fourier = 3;
        r.ensemble = 4;
        r.patience = 50;
    }
}.f) };
// Boards: shared blocks (every cell an example); no dropout.
const grid_before: Setting = .{ .label = "blocks 8,8, batch 16", .recipe = .{ .layers = &.{}, .blocks = &.{ 8, 8 }, .steps = 4000, .batch = 16 } };
const grid_fast: Setting = .{ .label = "blocks 4,4, batch 16", .recipe = .{ .layers = &.{}, .blocks = &.{ 4, 4 }, .steps = 4000, .batch = 16 } };
const grid_best: Setting = .{ .label = "blocks 8,8, batch 16", .recipe = .{ .layers = &.{}, .blocks = &.{ 8, 8 }, .steps = 4000, .batch = 16 } };

const items = [_]Item{
    .{ .name = "spirals 3 arms", .challenge = .{ .kind = .spirals, .level = 3 }, .before = sharp_before, .fast = sharp_fast, .best = sharp_best },
    .{ .name = "spirals 8 arms", .challenge = .{ .kind = .spirals, .level = 8 }, .before = sharp_before, .fast = sharp_fast, .best = sharp_best },
    .{ .name = "maze 8", .challenge = .{ .kind = .maze, .level = 8 }, .before = fine_before, .fast = fine_fast, .best = fine_best },
    .{ .name = "maze 16", .challenge = .{ .kind = .maze, .level = 16 }, .before = fine_before, .fast = fine_fast, .best = fine_best },
    .{ .name = "galaxy 2", .challenge = .{ .kind = .galaxy, .level = 2 }, .before = fine_before, .fast = fine_before, .best = fine_best },
    .{ .name = "galaxy 8", .challenge = .{ .kind = .galaxy, .level = 8 }, .before = fine_before, .fast = fine_before, .best = fine_best },
    .{ .name = "noisy 3 (300 rows)", .challenge = .{ .kind = .noisy, .level = 3 }, .before = noisy_before, .fast = noisy_fast, .best = noisy_best },
    .{ .name = "smooth 20 (20k rows)", .challenge = .{ .kind = .smooth, .level = 20 }, .before = smooth_before, .fast = smooth_before, .best = smooth_best },
    .{ .name = "life 8x8", .challenge = board(.life, 8), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "life 16x16", .challenge = board(.life, 16), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "life 32x32", .challenge = board(.life, 32), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "rule: square (Life)", .challenge = board(.rule, 0), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "rule: plus", .challenge = board(.rule, 1), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "rule: x", .challenge = board(.rule, 2), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "rule: star, reach 2", .challenge = board(.rule, 3), .before = grid_before, .fast = grid_before, .best = grid_best },
    .{ .name = "rule: wind", .challenge = board(.rule, 4), .before = grid_before, .fast = grid_before, .best = grid_best },
};

const Variant = enum { before, fast, best };
const variants = std.enums.values(Variant);
const seeds = 3;

fn settingOf(it: Item, v: Variant) Setting {
    return switch (v) {
        .before => it.before,
        .fast => it.fast,
        .best => it.best,
    };
}

const Row = struct { score: f64, worst: f64, whole: f64, secs: f64, ok: usize };

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const no_card = args.len > 1 and std.mem.eql(u8, args[1], "cpu");
    if (args.len > 2 or (args.len == 2 and !no_card)) {
        try out.print("usage: allchallenges [cpu]\n", .{});
        try out.flush();
        std.process.exit(2);
    }

    const sets = try arena.alloc(ch.Set, items.len);
    for (items, sets) |it, *s| s.* = try ch.make(arena, it.challenge);
    const dev: ?*zn.vulkan.Device = if (no_card) null else zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);

    var rows: [variants.len][items.len]Row = undefined;
    var walls: [variants.len]f64 = undefined;
    for (variants, 0..) |v, vi| {
        const jobs = try arena.alloc(ch.Job, items.len);
        for (items, sets, jobs) |it, *s, *j| {
            var r = settingOf(it, v).recipe;
            r.seed = 100;
            j.* = .{ .recipe = r, .set = s, .on = pinFor(it.challenge, dev != null) };
        }
        const outcomes = try arena.alloc(ch.Outcome, items.len * seeds);
        const st = try ch.runMany(gpa, io, jobs, seeds, outcomes, .{ .device = dev });
        walls[vi] = st.wall_s + st.trial_s;
        for (items, 0..) |it, i| {
            var row: Row = .{ .score = 0, .worst = std.math.inf(f64), .whole = 0, .secs = 0, .ok = 0 };
            var n_whole: usize = 0;
            for (outcomes[i * seeds ..][0..seeds]) |o| {
                if (!o.ok) continue;
                row.ok += 1;
                const val = if (it.challenge.kind == .maze) o.score.pixels else o.score.value;
                row.score += val;
                row.worst = @min(row.worst, val);
                if (!std.math.isNan(o.score.whole)) {
                    row.whole += o.score.whole;
                    n_whole += 1;
                }
                row.secs += o.secs;
            }
            // NaN where no seed gave a value (failed runs, or no boards score).
            const nan = std.math.nan(f64);
            const n: f64 = @floatFromInt(row.ok);
            row.score = if (row.ok == 0) nan else row.score / n;
            row.worst = if (row.ok == 0) nan else row.worst;
            row.secs = if (row.ok == 0) nan else row.secs / n;
            row.whole = if (n_whole == 0) nan else row.whole / @as(f64, @floatFromInt(n_whole));
            rows[vi][i] = row;
        }
    }

    try out.print("# Every challenge, three settings\n\n{d} seeds each, mean score (worst seed) / seconds per run. Score: share right (spirals, boards: cells), pixel centres right (mazes), share of the variance explained (galaxy, noisy, smooth); higher is better. before: the old guide; fast: fastest near the best; best: most accurate measured. Boards train on the card (seconds: all seeds as one population), the rest on CPU threads (seconds: one seed, every thread busy).\n\n| challenge | before | fast | best | fast vs before |\n| --- | --- | --- | --- | --- |\n", .{seeds});
    for (items, 0..) |it, i| {
        try out.print("| {s} |", .{it.name});
        for (variants, 0..) |v, vi| {
            const r = rows[vi][i];
            try out.print(" {d:.4} ({d:.4}) / {d:.1} s<br>{s} |", .{ r.score, r.worst, r.secs, settingOf(it, v).label });
        }
        const b = rows[0][i];
        const f = rows[1][i];
        try out.print(" {d:.1}x faster, score {s}{d:.4} |\n", .{ b.secs / @max(f.secs, 1e-9), if (f.score >= b.score) "+" else "", f.score - b.score });
    }
    try out.print("\nWall time of each pass (all {d} runs, trials included): before {d:.1} s, fast {d:.1} s, best {d:.1} s.\n", .{ items.len * seeds, walls[0], walls[1], walls[2] });
    for (items, 0..) |_, i| for (variants, 0..) |_, vi| {
        if (rows[vi][i].ok < seeds) try out.print("**{s} {t}: {d} of {d} seeds failed**\n", .{ items[i].name, variants[vi], seeds - rows[vi][i].ok, seeds });
    };

    const stamp = try history.stampNow(arena, io);
    const old = try upgrade(arena, try history.read(arena, io, history_path));
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (items, 0..) |it, i| for (variants, 0..) |v, vi| {
        const r = rows[vi][i];
        try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{t}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.3}\t{d:.1}\t{t}\n", .{ stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", it.name, v, settingOf(it, v).label, r.ok, r.score, r.worst, r.whole, r.secs, walls[vi], pinFor(it.challenge, dev != null) });
    };
    try history.write(io, history_path, header, old, lines.written());
    try out.print("Saved to {s} ({s}, commit {s}{s}).\n", .{ history_path, stamp.date, stamp.commit, if (stamp.dirty) ", with uncommitted changes" else "" });
    try out.flush();
}
