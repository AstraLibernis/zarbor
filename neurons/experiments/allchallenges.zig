// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Every challenge (src/challenges.zig) at a few levels, each with the
//! setting the measurements recommend for its kind of data (the README's
//! which-option guide), 3 seeds, all through `challenges.runMany` (the
//! runner: every CPU thread and the card, placed by trial). One table:
//! score, time, and where the runs went. `cpu` runs the same without the
//! card, to compare the wall time.
//!
//!   zig build allchallenges -Doptimize=ReleaseFast && zig-out/bin/allchallenges [cpu]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

const deep: []const u32 = &.{ 128, 128, 128 };

const Item = struct { name: []const u8, challenge: ch.Challenge, recipe: Recipe, setting: []const u8 };

/// Life and rule boards: 1000 test boards; the rest: 5000 test rows.
fn board(kind: ch.Kind, level: u32) ch.Challenge {
    return .{ .kind = kind, .level = level, .test_rows = 1000 };
}

const sharp: Recipe = .{ .steps = 30_000, .batch = 64 };
const fine: Recipe = .{ .layers = deep, .steps = 30_000, .batch = 64, .fourier = 3, .schedule = .{ .cosine = .{} } };
// Not with weight decay 1: sigmoid and decay together collapse (0.65 of
// the variance against 0.06; docs/PLAN.md "Every challenge").
const noisy: Recipe = .{ .steps = 30_000, .batch = 64, .act = .sigmoid, .ensemble = 4 };
const smooth: Recipe = .{ .steps = 30_000, .batch = 64, .act = .softplus, .fourier = 3, .ensemble = 4 };
const grid: Recipe = .{ .layers = &.{}, .blocks = &.{ 8, 8 }, .steps = 4000, .batch = 16 };

const items = [_]Item{
    .{ .name = "spirals 3 arms", .challenge = .{ .kind = .spirals, .level = 3 }, .recipe = sharp, .setting = "defaults (ReLU 64,64)" },
    .{ .name = "spirals 8 arms", .challenge = .{ .kind = .spirals, .level = 8 }, .recipe = sharp, .setting = "defaults (ReLU 64,64)" },
    .{ .name = "maze 8", .challenge = .{ .kind = .maze, .level = 8 }, .recipe = fine, .setting = "fourier 3, 128x3, cosine" },
    .{ .name = "maze 16", .challenge = .{ .kind = .maze, .level = 16 }, .recipe = fine, .setting = "fourier 3, 128x3, cosine" },
    .{ .name = "galaxy 2", .challenge = .{ .kind = .galaxy, .level = 2 }, .recipe = fine, .setting = "fourier 3, 128x3, cosine" },
    .{ .name = "galaxy 8", .challenge = .{ .kind = .galaxy, .level = 8 }, .recipe = fine, .setting = "fourier 3, 128x3, cosine" },
    .{ .name = "noisy 3 (300 rows)", .challenge = .{ .kind = .noisy, .level = 3 }, .recipe = noisy, .setting = "sigmoid, ensemble 4" },
    .{ .name = "smooth 20 (20k rows)", .challenge = .{ .kind = .smooth, .level = 20 }, .recipe = smooth, .setting = "softplus, fourier 3, ensemble 4" },
    .{ .name = "life 8x8", .challenge = board(.life, 8), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "life 16x16", .challenge = board(.life, 16), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "life 32x32", .challenge = board(.life, 32), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "rule: square (Life)", .challenge = board(.rule, 0), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "rule: plus", .challenge = board(.rule, 1), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "rule: x", .challenge = board(.rule, 2), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "rule: star, reach 2", .challenge = board(.rule, 3), .recipe = grid, .setting = "blocks 8,8, batch 16" },
    .{ .name = "rule: wind", .challenge = board(.rule, 4), .recipe = grid, .setting = "blocks 8,8, batch 16" },
};

const seeds = 3;

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const no_card = args.len > 1 and std.mem.eql(u8, args[1], "cpu");

    const sets = try arena.alloc(ch.Set, items.len);
    const jobs = try arena.alloc(ch.Job, items.len);
    for (items, sets, jobs) |it, *s, *j| {
        s.* = try ch.make(arena, it.challenge);
        var r = it.recipe;
        r.seed = 100;
        j.* = .{ .recipe = r, .set = s };
    }
    const outcomes = try arena.alloc(ch.Outcome, items.len * seeds);
    const dev: ?*zn.vulkan.Device = if (no_card) null else zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const st = try ch.runMany(gpa, init.io, jobs, seeds, outcomes, .{ .device = dev });

    try out.print("# Every challenge through the runner\n\nRecommended setting per kind of data, {d} seeds each, mean (worst seed). Score: share right for spirals; pixel centres right for mazes; error as a share of the variance for galaxy, noisy, smooth (lower is better); for boards, cells right / boards entirely right. Card: seeds that ran on the card.\n\n", .{seeds});
    try out.print("| challenge | setting | score | worst seed | best step | s per run | card |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n", .{});
    for (items, 0..) |it, i| {
        const os = outcomes[i * seeds ..][0..seeds];
        const lower = !it.challenge.kind.classifies();
        const boards = it.challenge.kind == .life or it.challenge.kind == .rule;
        var mean: f64 = 0;
        var whole: f64 = 0;
        var worst: f64 = if (lower) 0 else 1;
        var steps: f64 = 0;
        var secs: f64 = 0;
        var card: usize = 0;
        var ok: usize = 0;
        for (os) |o| {
            if (!o.ok) continue;
            ok += 1;
            const v = if (it.challenge.kind == .maze) o.score.pixels else o.score.value;
            mean += v;
            worst = if (lower) @max(worst, v) else @min(worst, v);
            if (boards) whole += o.score.whole;
            steps += @floatFromInt(o.best_step);
            secs += o.secs;
            card += @intFromBool(o.on_card);
        }
        const n: f64 = @floatFromInt(@max(ok, 1));
        if (boards) {
            try out.print("| {s} | {s} | {d:.4} / {d:.3} | {d:.4} | {d:.0} | {d:.1} | {d}/{d} |\n", .{ it.name, it.setting, mean / n, whole / n, worst, steps / n, secs / n, card, seeds });
        } else {
            try out.print("| {s} | {s} | {d:.4} | {d:.4} | {d:.0} | {d:.1} | {d}/{d} |\n", .{ it.name, it.setting, mean / n, worst, steps / n, secs / n, card, seeds });
        }
        if (ok < seeds) try out.print("(**{d} of {d} seeds failed**)\n", .{ seeds - ok, seeds });
    }
    try out.print("\n{d} runs: {d} on the card in {d} populations ({d} backups, {d} won), {d} on CPU threads, {d} failed. {d:.1} s wall plus {d:.1} s of trials ({d} shapes){s}.\n", .{
        items.len * seeds, st.card_runs, st.card_groups, st.backups, st.backups_won, st.cpu_runs, st.failed, st.wall_s, st.trial_s, st.shapes, if (dev == null) ", no card" else "",
    });
    try out.print("Ran out of work: CPU threads {d:.1}-{d:.1} s, the card {d:.1} s. The card's thread: {d:.1} s training, {d:.1} s setup, {d:.1} s scoring.\n", .{ st.cpu_first_idle_s, st.cpu_last_idle_s, st.card_idle_s, st.card_fit_s, st.card_setup_s, st.card_done_s });
    try out.flush();
}
