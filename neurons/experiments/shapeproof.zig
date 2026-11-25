// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Do patch shapes help, or would learning what to ignore, more neurons,
//! or neurons with their own weights do as well? Every grid rule (the 5
//! named ones and `random` random ones, neighbourhoods nobody picked), at
//! a range of training boards, 5 seeds, against these networks:
//!
//!   patch (rule's shape)   a block that sees exactly what the rule reads
//!   patch (read off)       train the 5x5 square, keep the positions its
//!                          weights use (conv.maskFrom at 0.3), retrain
//!                          (same start and data order): nothing known
//!   square 3x3, 5x5        learn their own zeros
//!   5x5 + weight decay     the same, pushed toward zero
//!   5x5, 64 channels       4x the neurons
//!   locally connected 5x5  the 5x5 window, every cell its own weights
//!   wall                   a dense layer: every weight its own, no window
//!
//! Fixed training (4,000 steps of 8 boards, nothing held back) so every
//! network sees the same boards the same number of times. Score: test
//! boards entirely right (500 boards). Paired comparisons count, per
//! (rule, boards, seed), which of two networks did better, with a sign
//! test. Results go to docs/history/shapeproof.tsv.
//!
//!   zig build shapeproof -Doptimize=ReleaseFast && zig-out/bin/shapeproof [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const history_dir = "docs/history";
const history_path = "docs/history/shapeproof.tsv";
const header = "date\tcommit\tdirty\trule\tboards\tnetwork\tseeds\tboards_right\tcells_right\tsecs\n";

const random_n = 12;
const board_counts = [_]usize{ 2, 3, 5, 10, 20, 50 };
const seeds = 5;
const steps = 4000;
const test_boards = 500;
/// A run counts as solved at this share of test boards entirely right.
const solved_at = 0.99;
/// A paired difference under this (in boards right) is a tie.
const tie = 0.01;

const Arm = enum {
    matched,
    read_off,
    square3,
    square5,
    square5_decay,
    square5_wide,
    local5,
    wall,

    fn label(a: Arm) []const u8 {
        return switch (a) {
            .matched => "patch (rule's shape)",
            .read_off => "patch (read off the 5x5)",
            .square3 => "square 3x3",
            .square5 => "square 5x5",
            .square5_decay => "square 5x5 + weight decay 0.1",
            .square5_wide => "square 5x5, 64 channels",
            .local5 => "locally connected 5x5",
            .wall => "wall (dense 256)",
        };
    }
};
const arms = std.enums.values(Arm);

const sixteen: []const u32 = &.{16};
const sixty_four: []const u32 = &.{64};
const none: []const u32 = &.{};
const wall_layers: []const u32 = &.{256};

fn recipeFor(a: Arm, rule: ch.Rule, n_steps: usize) Recipe {
    var r: Recipe = .{ .layers = none, .blocks = sixteen, .block_k = 5, .batch = 8, .steps = n_steps, .holdout = 0, .seed = 100 };
    switch (a) {
        .matched => {
            r.block_k = 2 * rule.reach + 1;
            r.block_mask = rule.needs();
        },
        .read_off => unreachable, // built from the 5x5's outcomes
        .square3 => r.block_k = 3,
        .square5 => {},
        .square5_decay => r.optimizer.weight_decay = 0.1,
        .square5_wide => r.blocks = sixty_four,
        .local5 => r.block_shared = false,
        .wall => {
            r.blocks = none;
            r.layers = wall_layers;
        },
    }
    return r;
}

/// The comparisons that answer the question.
const pairs = [_]struct { Arm, Arm, []const u8 }{
    .{ .read_off, .square5, "reading the shape off, against keeping the 5x5" },
    .{ .matched, .square5, "the rule's shape, against the 5x5" },
    .{ .matched, .read_off, "the rule's shape, against the read-off one" },
    .{ .square5_decay, .square5, "weight decay, against plain 5x5" },
    .{ .square5_wide, .square5, "4x the neurons, against the 5x5" },
    .{ .square5, .local5, "shared weights, against every cell its own" },
    .{ .local5, .wall, "a window, against no window" },
    .{ .read_off, .square5_wide, "the read-off shape, against 4x the neurons" },
};

const Key = struct { rule: usize, boards: usize, arm: Arm };

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const dry = args.len > 1 and std.mem.eql(u8, args[1], "dry");

    // Rules: the named ones, then random ones.
    var levels: std.ArrayList(u32) = .empty;
    for (0..ch.rules.len) |i| try levels.append(arena, @intCast(i));
    for (0..random_n) |i| try levels.append(arena, @intCast(ch.random_rules + i));
    if (dry) levels.shrinkRetainingCapacity(3);
    const counts: []const usize = if (dry) &.{ 3, 20 } else &board_counts;
    const n_seeds: usize = if (dry) 2 else seeds;
    const n_steps: usize = if (dry) steps / 10 else steps;

    const n_sets = levels.items.len * counts.len;
    const sets = try arena.alloc(ch.Set, n_sets);
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |b, bi| {
        sets[ri * counts.len + bi] = try ch.make(arena, .{ .kind = .rule, .level = lv, .rows = b, .test_rows = test_boards });
    };

    // Every network but the read-off patch, in one runner call.
    var jobs: std.ArrayList(ch.Job) = .empty;
    var keys: std.ArrayList(Key) = .empty;
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |_, bi| for (arms) |a| {
        if (a == .read_off) continue;
        try jobs.append(arena, .{ .recipe = recipeFor(a, ch.ruleOf(lv), n_steps), .set = &sets[ri * counts.len + bi], .read_mask = if (a == .square5) 0.3 else null });
        try keys.append(arena, .{ .rule = ri, .boards = bi, .arm = a });
    };
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const first = try arena.alloc(ch.Outcome, jobs.items.len * n_seeds);
    const st1 = try ch.runMany(gpa, io, jobs.items, n_seeds, first, .{ .device = dev });

    // The read-off patch: per 5x5 seed, its own mask, the same start and
    // data order (seed 100 + s, shuffled as seed 100).
    var jobs2: std.ArrayList(ch.Job) = .empty;
    var from: std.ArrayList(struct { key: usize, seed: usize }) = .empty;
    for (keys.items, 0..) |k, ji| {
        if (k.arm != .square5) continue;
        for (0..n_seeds) |s| {
            const o = first[ji * n_seeds + s];
            if (!o.ok or o.mask == 0) continue;
            var r = recipeFor(.square5, ch.ruleOf(levels.items[k.rule]), n_steps);
            r.block_mask = o.mask;
            r.seed = 100 + s;
            r.shuffle_seed = 100;
            try jobs2.append(arena, .{ .recipe = r, .set = jobs.items[ji].set });
            try from.append(arena, .{ .key = ji, .seed = s });
        }
    }
    const second = try arena.alloc(ch.Outcome, jobs2.items.len);
    const st2 = try ch.runMany(gpa, io, jobs2.items, 1, second, .{ .device = dev });

    // Scores by [rule][boards][arm][seed] (NaN: missing).
    const n_arms = arms.len;
    const score = try arena.alloc(f64, n_sets * n_arms * n_seeds);
    const cells = try arena.alloc(f64, n_sets * n_arms * n_seeds);
    const secs = try arena.alloc(f64, n_sets * n_arms * n_seeds);
    @memset(score, std.math.nan(f64));
    @memset(cells, std.math.nan(f64));
    @memset(secs, 0);
    const at = struct {
        fn f(ri: usize, bi: usize, a: Arm, s: usize, nb: usize, ns: usize) usize {
            return (((ri * nb + bi) * arms.len) + @backingInt(a)) * ns + s;
        }
    }.f;
    for (keys.items, 0..) |k, ji| for (0..n_seeds) |s| {
        const o = first[ji * n_seeds + s];
        if (!o.ok) continue;
        const i = at(k.rule, k.boards, k.arm, s, counts.len, n_seeds);
        score[i] = o.score.whole;
        cells[i] = o.score.value;
        secs[i] = o.secs;
    };
    for (from.items, second) |f, o| {
        if (!o.ok) continue;
        const k = keys.items[f.key];
        const i = at(k.rule, k.boards, .read_off, f.seed, counts.len, n_seeds);
        score[i] = o.score.whole;
        cells[i] = o.score.value;
        secs[i] = o.secs;
    }

    try out.print("# Do patch shapes help? (shapeproof{s})\n\n{d} rules ({d} named, {d} random), {d} seeds, {d} test boards each; {d} steps of 8 boards, nothing held back. Score: share of test boards entirely right.\n", .{ if (dry) " dry" else "", levels.items.len, @min(levels.items.len, ch.rules.len), levels.items.len -| ch.rules.len, n_seeds, test_boards, n_steps });

    // 1. Mean boards right, over rules and seeds.
    try out.print("\n## Boards entirely right, mean over every rule and seed\n\n| network |", .{});
    for (counts) |b| try out.print(" {d} boards |", .{b});
    try out.print("\n| --- |", .{});
    for (counts) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (arms) |a| {
        try out.print("| {s} |", .{a.label()});
        for (0..counts.len) |bi| {
            var sum: f64 = 0;
            var n: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                const v = score[at(ri, bi, a, s, counts.len, n_seeds)];
                if (std.math.isNan(v)) continue;
                sum += v;
                n += 1;
            };
            if (n == 0) try out.print(" - |", .{}) else try out.print(" {d:.3} |", .{sum / @as(f64, @floatFromInt(n))});
        }
        try out.print("\n", .{});
    }

    // 2. Solved runs.
    try out.print("\n## Runs solved (at least {d:.0}% of test boards entirely right), out of {d} (rules x seeds)\n\n| network |", .{ solved_at * 100, levels.items.len * n_seeds });
    for (counts) |b| try out.print(" {d} boards |", .{b});
    try out.print("\n| --- |", .{});
    for (counts) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (arms) |a| {
        try out.print("| {s} |", .{a.label()});
        for (0..counts.len) |bi| {
            var n: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                if (score[at(ri, bi, a, s, counts.len, n_seeds)] >= solved_at) n += 1;
            };
            try out.print(" {d} |", .{n});
        }
        try out.print("\n", .{});
    }

    // 3. Paired comparisons.
    try out.print("\n## Paired: which of two networks did better on the same rule, boards and seed\n\nwins / ties / losses for the first, ties under {d:.2} of boards right; p: two-sided sign test (ties dropped).\n\n| comparison |", .{tie});
    for (counts) |b| try out.print(" {d} boards |", .{b});
    try out.print(" all |\n| --- |", .{});
    for (counts) |_| try out.print(" --- |", .{});
    try out.print(" --- |\n", .{});
    for (pairs) |pr| {
        try out.print("| {s} |", .{pr[2]});
        var tw: usize = 0;
        var tt: usize = 0;
        var tl: usize = 0;
        for (0..counts.len) |bi| {
            var wins: usize = 0;
            var ties: usize = 0;
            var losses: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                const x = score[at(ri, bi, pr[0], s, counts.len, n_seeds)];
                const y = score[at(ri, bi, pr[1], s, counts.len, n_seeds)];
                if (std.math.isNan(x) or std.math.isNan(y)) continue;
                if (@abs(x - y) < tie) ties += 1 else if (x > y) wins += 1 else losses += 1;
            };
            tw += wins;
            tt += ties;
            tl += losses;
            try out.print(" {d}/{d}/{d} p {d:.3} |", .{ wins, ties, losses, history.signTest(wins, losses) });
        }
        try out.print(" {d}/{d}/{d} p {e:.1} |\n", .{ tw, tt, tl, history.signTest(tw, tl) });
    }

    // 4. Per rule at a scarce count.
    const scarce: usize = if (dry) 0 else 2; // 5 boards
    try out.print("\n## Per rule at {d} boards: boards entirely right, mean of seeds\n\n| rule | neighbourhood cells |", .{counts[scarce]});
    for (arms) |a| try out.print(" {s} |", .{a.label()});
    try out.print("\n| --- | ---: |", .{});
    for (arms) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (levels.items, 0..) |lv, ri| {
        const rule = ch.ruleOf(lv);
        if (lv >= ch.random_rules) try out.print("| random {d} |", .{lv - ch.random_rules}) else try out.print("| {s} |", .{rule.name});
        try out.print(" {d} |", .{@popCount(rule.needs()) - 1});
        for (arms) |a| {
            var sum: f64 = 0;
            var n: usize = 0;
            for (0..n_seeds) |s| {
                const v = score[at(ri, scarce, a, s, counts.len, n_seeds)];
                if (std.math.isNan(v)) continue;
                sum += v;
                n += 1;
            }
            if (n == 0) try out.print(" - |", .{}) else try out.print(" {d:.2} |", .{sum / @as(f64, @floatFromInt(n))});
        }
        try out.print("\n", .{});
    }
    try out.print("\n{d} + {d} runs; first pass {d:.1} s wall ({d} on the card), read-off pass {d:.1} s ({d} on the card)\n", .{ first.len, second.len, st1.wall_s, st1.card_runs, st2.wall_s, st2.card_runs });
    if (dry) {
        try out.print("Dry run: nothing saved.\n", .{});
        return out.flush();
    }

    // History: one row per (rule, boards, network).
    const stamp = try history.stampNow(arena, io);
    const old = try history.read(arena, io, history_path);
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |b, bi| for (arms) |a| {
        var sb: f64 = 0;
        var sc: f64 = 0;
        var ss: f64 = 0;
        var n: usize = 0;
        for (0..n_seeds) |s| {
            const i = at(ri, bi, a, s, counts.len, n_seeds);
            if (std.math.isNan(score[i])) continue;
            sb += score[i];
            sc += cells[i];
            ss += secs[i];
            n += 1;
        }
        const nf: f64 = @floatFromInt(@max(n, 1));
        try lines.writer.print("{s}\t{s}\t{s}\t{d}\t{d}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.3}\n", .{ stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", lv, b, a.label(), n, sb / nf, sc / nf, ss / nf });
    };
    try history.write(io, history_dir, history_path, header, old, lines.written());
    try out.print("Saved {d} rows to {s} ({s}, commit {s}{s}).\n", .{ levels.items.len * counts.len * arms.len, history_path, stamp.date, stamp.commit, if (stamp.dirty) ", with uncommitted changes" else "" });
    try out.flush();
}

test {
    _ = history;
}
