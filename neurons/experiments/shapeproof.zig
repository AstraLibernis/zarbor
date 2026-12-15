// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Do patch shapes help, and how do they compare with other ways to make a
//! network ignore things? Every grid rule (the 5 named ones and `random_n`
//! random ones, neighbourhoods nobody picked) on 10x10 boards, the same
//! challenge from very few training boards to many, 5 seeds, fixed
//! training (nothing held back, so every network sees the same boards the
//! same number of times). Score: test boards entirely right (500 boards).
//!
//! Modes (each its own network list, board counts, training length and
//! history file under docs/history):
//!
//!   (default)  shape against learning, more neurons and unshared weights:
//!              the rule's shape, a shape read off a trained 5x5, squares
//!              3x3 and 5x5, 5x5 with weight decay, with 4x the channels,
//!              locally connected 5x5, a wall. 2-50 boards, 4,000 steps.
//!   dropout    shape against dropout ("forget a portion"): the 5x5 with
//!              dropout 0.1, 0.3, 0.5, the rule's shape, the read-off
//!              shape, the shape with dropout 0.3. 1-200 boards, 12,000
//!              steps (so the most data is not capped by training).
//!
//! The read-off shape: train the 5x5, keep the window positions its
//! weights use (conv.maskFrom at 0.3 of the largest), retrain from the same
//! start and data order. Paired comparisons count, per (rule, boards,
//! seed), which of two networks did better, with a sign test.
//!
//!   zig build neurons-shapeproof -Doptimize=ReleaseFast && zig-out/bin/shapeproof [--dropout] [--dry]

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const header = "date\tcommit\tdirty\trule\tboards\tnetwork\tseeds\tboards_right\tcells_right\tsecs\tboards_median\n";
/// The header before `boards_median` (rows under it kept none).
const header_v1 = "date\tcommit\tdirty\trule\tboards\tnetwork\tseeds\tboards_right\tcells_right\tsecs\n";

const random_n = 12;
const seeds = 5;
const test_boards = 500;
/// A run counts as solved at this share of test boards entirely right.
const solved_at = 0.99;
/// A paired difference under this (in boards right) is a tie.
const tie = 0.01;
/// conv.maskFrom's cut for the read-off shape.
const read_cut = 0.3;

const Arm = enum {
    matched,
    read_off,
    square3,
    square5,
    square5_decay,
    square5_wide,
    local5,
    wall,
    drop10,
    drop30,
    drop50,
    matched_drop30,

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
            .drop10 => "square 5x5 + dropout 0.1",
            .drop30 => "square 5x5 + dropout 0.3",
            .drop50 => "square 5x5 + dropout 0.5",
            .matched_drop30 => "patch (rule's shape) + dropout 0.3",
        };
    }
};
const n_arms = std.enums.values(Arm).len;

const Pair = struct { Arm, Arm, []const u8 };

const Mode = struct {
    name: []const u8,
    arms: []const Arm,
    counts: []const usize,
    steps: usize,
    history: []const u8,
    pairs: []const Pair,
    /// Board count of the per-rule table (an index into `counts`).
    per_rule: usize,
};

const shape_mode: Mode = .{
    .name = "shapes",
    .arms = &.{ .matched, .read_off, .square3, .square5, .square5_decay, .square5_wide, .local5, .wall },
    .counts = &.{ 2, 3, 5, 10, 20, 50 },
    .steps = 4000,
    .history = "docs/history/shapeproof.tsv",
    .pairs = &.{
        .{ .read_off, .square5, "reading the shape off, against keeping the 5x5" },
        .{ .matched, .square5, "the rule's shape, against the 5x5" },
        .{ .matched, .read_off, "the rule's shape, against the read-off one" },
        .{ .square5_decay, .square5, "weight decay, against plain 5x5" },
        .{ .square5_wide, .square5, "4x the neurons, against the 5x5" },
        .{ .square5, .local5, "shared weights, against every cell its own" },
        .{ .local5, .wall, "a window, against no window" },
        .{ .read_off, .square5_wide, "the read-off shape, against 4x the neurons" },
    },
    .per_rule = 2,
};

const dropout_mode: Mode = .{
    .name = "dropout",
    .arms = &.{ .square5, .drop10, .drop30, .drop50, .matched, .read_off, .matched_drop30 },
    .counts = &.{ 1, 2, 3, 5, 10, 20, 50, 100, 200 },
    .steps = 12000,
    .history = "docs/history/shapeproof-dropout.tsv",
    .pairs = &.{
        .{ .drop10, .square5, "dropout 0.1, against none" },
        .{ .drop30, .square5, "dropout 0.3, against none" },
        .{ .drop50, .square5, "dropout 0.5, against none" },
        .{ .matched, .drop30, "the rule's shape, against dropout 0.3" },
        .{ .read_off, .drop30, "the read-off shape, against dropout 0.3" },
        .{ .read_off, .square5, "the read-off shape, against the plain 5x5" },
        .{ .matched_drop30, .matched, "the shape with dropout 0.3, against the shape alone" },
    },
    .per_rule = 3,
};

const sixteen: []const u32 = &.{16};
const sixty_four: []const u32 = &.{64};
const none: []const u32 = &.{};
const wall_layers: []const u32 = &.{256};

fn recipeFor(a: Arm, rule: ch.Rule, n_steps: usize) Recipe {
    var r: Recipe = .{ .layers = none, .blocks = sixteen, .block_k = 5, .batch = 8, .steps = n_steps, .holdout = 0, .seed = 100 };
    switch (a) {
        .matched, .matched_drop30 => {
            r.block_k = 2 * rule.reach + 1;
            r.block_mask = rule.needs();
            if (a == .matched_drop30) r.optimizer.dropout = 0.3;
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
        .drop10 => r.optimizer.dropout = 0.1,
        .drop30 => r.optimizer.dropout = 0.3,
        .drop50 => r.optimizer.dropout = 0.5,
    }
    return r;
}

const Key = struct { rule: usize, boards: usize, arm: Arm };

fn has(m: Mode, a: Arm) bool {
    return std.mem.findScalar(Arm, m.arms, a) != null;
}

pub fn main(init: std.process.Init) !void {
    version.answer(init, "shapeproof");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var mode = shape_mode;
    var dry = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--dropout")) mode = dropout_mode else if (std.mem.eql(u8, a, "--dry")) dry = true else {
            try out.print("usage: shapeproof [--dropout] [--dry]\n", .{});
            return out.flush();
        }
    }

    // Rules: the named ones, then random ones.
    var levels: std.ArrayList(u32) = .empty;
    for (0..ch.rules.len) |i| try levels.append(arena, @intCast(i));
    for (0..random_n) |i| try levels.append(arena, @intCast(ch.random_rules + i));
    if (dry) levels.shrinkRetainingCapacity(3);
    const counts: []const usize = if (dry) &.{ mode.counts[1], mode.counts[mode.counts.len - 1] } else mode.counts;
    const n_seeds: usize = if (dry) 2 else seeds;
    const n_steps: usize = if (dry) mode.steps / 10 else mode.steps;
    const per_rule: usize = if (dry) 0 else mode.per_rule;

    const n_sets = levels.items.len * counts.len;
    const sets = try arena.alloc(ch.Set, n_sets);
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |b, bi| {
        sets[ri * counts.len + bi] = try ch.make(arena, .{ .kind = .rule, .level = lv, .rows = b, .test_rows = test_boards });
    };

    // Every network but the read-off patch, in one runner call (the 5x5
    // reads its patch off when the read-off one is wanted).
    const reading = has(mode, .read_off);
    var jobs: std.ArrayList(ch.Job) = .empty;
    var keys: std.ArrayList(Key) = .empty;
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |_, bi| for (mode.arms) |a| {
        if (a == .read_off) continue;
        try jobs.append(arena, .{ .recipe = recipeFor(a, ch.ruleOf(lv), n_steps), .set = &sets[ri * counts.len + bi], .read_mask = if (a == .square5 and reading) read_cut else null });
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
    if (reading) for (keys.items, 0..) |k, ji| {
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
    };
    const second = try arena.alloc(ch.Outcome, jobs2.items.len);
    const st2 = try ch.runMany(gpa, io, jobs2.items, 1, second, .{ .device = dev });

    // Scores by [rule][boards][arm][seed] (NaN: missing).
    const size = n_sets * n_arms * n_seeds;
    const score = try arena.alloc(f64, size);
    const cells = try arena.alloc(f64, size);
    const secs = try arena.alloc(f64, size);
    @memset(score, std.math.nan(f64));
    @memset(cells, std.math.nan(f64));
    @memset(secs, 0);
    const Ix = struct {
        nb: usize,
        ns: usize,
        fn at(x: @This(), ri: usize, bi: usize, a: Arm, s: usize) usize {
            return (((ri * x.nb + bi) * n_arms) + @backingInt(a)) * x.ns + s;
        }
    };
    const ix: Ix = .{ .nb = counts.len, .ns = n_seeds };
    for (keys.items, 0..) |k, ji| for (0..n_seeds) |s| {
        const o = first[ji * n_seeds + s];
        if (!o.ok) continue;
        const i = ix.at(k.rule, k.boards, k.arm, s);
        score[i] = o.score.whole;
        cells[i] = o.score.value;
        secs[i] = o.secs;
    };
    for (from.items, second) |f, o| {
        if (!o.ok) continue;
        const k = keys.items[f.key];
        const i = ix.at(k.rule, k.boards, .read_off, f.seed);
        score[i] = o.score.whole;
        cells[i] = o.score.value;
        secs[i] = o.secs;
    }

    try out.print("# Do patch shapes help? (shapeproof {s}{s})\n\n{d} rules ({d} named, {d} random) on 10x10 boards, {d} seeds, {d} test boards each; {d} steps of 8 boards, nothing held back. Score: share of test boards entirely right.\n", .{ mode.name, if (dry) ", dry" else "", levels.items.len, @min(levels.items.len, ch.rules.len), levels.items.len -| ch.rules.len, n_seeds, test_boards, n_steps });

    // 1. Mean boards right, over rules and seeds.
    try out.print("\n## Boards entirely right, mean over every rule and seed\n\n| network |", .{});
    for (counts) |b| try out.print(" {d} |", .{b});
    try out.print("\n| --- |", .{});
    for (counts) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (mode.arms) |a| {
        try out.print("| {s} |", .{a.label()});
        for (0..counts.len) |bi| {
            var sum: f64 = 0;
            var n: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                const v = score[ix.at(ri, bi, a, s)];
                if (std.math.isNan(v)) continue;
                sum += v;
                n += 1;
            };
            if (n == 0) try out.print(" - |", .{}) else try out.print(" {d:.3} |", .{sum / @as(f64, @floatFromInt(n))});
        }
        try out.print("\n", .{});
    }
    try out.print("\n(columns: training boards)\n", .{});

    // 2. Solved runs.
    try out.print("\n## Runs solved (at least {d:.0}% of test boards entirely right), out of {d} (rules x seeds)\n\n| network |", .{ solved_at * 100, levels.items.len * n_seeds });
    for (counts) |b| try out.print(" {d} |", .{b});
    try out.print("\n| --- |", .{});
    for (counts) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (mode.arms) |a| {
        try out.print("| {s} |", .{a.label()});
        for (0..counts.len) |bi| {
            var n: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                if (score[ix.at(ri, bi, a, s)] >= solved_at) n += 1;
            };
            try out.print(" {d} |", .{n});
        }
        try out.print("\n", .{});
    }

    // 3. Paired comparisons.
    try out.print("\n## Paired: which of two networks did better on the same rule, boards and seed\n\nwins / ties / losses for the first, ties under {d:.2} of boards right; p: two-sided sign test (ties dropped).\n\n| comparison |", .{tie});
    for (counts) |b| try out.print(" {d} |", .{b});
    try out.print(" all |\n| --- |", .{});
    for (counts) |_| try out.print(" --- |", .{});
    try out.print(" --- |\n", .{});
    for (mode.pairs) |pr| {
        try out.print("| {s} |", .{pr[2]});
        var tw: usize = 0;
        var tt: usize = 0;
        var tl: usize = 0;
        for (0..counts.len) |bi| {
            var wins: usize = 0;
            var ties: usize = 0;
            var losses: usize = 0;
            for (0..levels.items.len) |ri| for (0..n_seeds) |s| {
                const x = score[ix.at(ri, bi, pr[0], s)];
                const y = score[ix.at(ri, bi, pr[1], s)];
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
    try out.print("\n## Per rule at {d} boards: boards entirely right, mean of seeds\n\n| rule | neighbourhood cells |", .{counts[per_rule]});
    for (mode.arms) |a| try out.print(" {s} |", .{a.label()});
    try out.print("\n| --- | ---: |", .{});
    for (mode.arms) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (levels.items, 0..) |lv, ri| {
        const rule = ch.ruleOf(lv);
        if (lv >= ch.random_rules) try out.print("| random {d} |", .{lv - ch.random_rules}) else try out.print("| {s} |", .{rule.name});
        try out.print(" {d} |", .{@popCount(rule.needs()) - 1});
        for (mode.arms) |a| {
            var sum: f64 = 0;
            var n: usize = 0;
            for (0..n_seeds) |s| {
                const v = score[ix.at(ri, per_rule, a, s)];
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
    const old = try history.upgrade(arena, try history.read(arena, io, mode.history), header_v1, header, "\tnan");
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (levels.items, 0..) |lv, ri| for (counts, 0..) |b, bi| for (mode.arms) |a| {
        var sb: f64 = 0;
        var sc: f64 = 0;
        var ss: f64 = 0;
        var n: usize = 0;
        var vals: [seeds]f64 = @splat(std.math.nan(f64));
        for (0..n_seeds) |s| {
            const i = ix.at(ri, bi, a, s);
            if (std.math.isNan(score[i])) continue;
            vals[n] = score[i];
            sb += score[i];
            sc += cells[i];
            ss += secs[i];
            n += 1;
        }
        // NaN when no seed of this network finished.
        const nf: f64 = if (n == 0) std.math.nan(f64) else @floatFromInt(n);
        try lines.writer.print("{s}\t{s}\t{s}\t{d}\t{d}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.3}\t{d:.6}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), lv, b, a.label(), n, sb / nf, sc / nf, ss / nf, history.median(&vals) });
    };
    try history.write(io, mode.history, header, old, lines.written());
    try out.print("Saved {d} rows to {s} ({s}, commit {s}{s}).\n", .{ levels.items.len * counts.len * mode.arms.len, mode.history, stamp.date, stamp.commit, stamp.note() });
    try out.flush();
}

test {
    _ = history;
}

test "every network a mode compares is in its list" {
    for ([_]Mode{ shape_mode, dropout_mode }) |m| {
        for (m.pairs) |p| try std.testing.expect(has(m, p[0]) and has(m, p[1]));
        try std.testing.expect(m.per_rule < m.counts.len);
        // The read-off shape is read off the 5x5.
        if (has(m, .read_off)) try std.testing.expect(has(m, .square5));
    }
}
