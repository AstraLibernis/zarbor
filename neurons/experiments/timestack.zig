// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Time as the third axis (docs/PLAN.md D2d): the next board of a flat
//! game from its last three boards (src/timestack.zig), under three
//! rules: plain Life on the current board, Life with memory (no birth
//! where the cell lived before), Life over space and time. Four ways to
//! read the same three boards, each run on the same data:
//!
//! - depth, cube: the boards stacked 3 deep, a 3x3x3 block (27 cells);
//! - depth, now only: the same block masked to the current board (9);
//! - depth, now + own past: the current board and the cell itself one and
//!   two steps ago (11: exactly what Life with memory reads);
//! - channels: one flat board, 3 values per cell, a flat 3x3 block (27
//!   numbers).
//!
//! Score: share of the next board's cells right (10x10 boards), next to
//! "dead everywhere". Then the time per training step of depth against
//! channels, on one CPU thread and on the card: stacked as depth, the
//! network computes all three layers to use one.
//!
//!   zig build timestack && zig-out/bin/timestack [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const ts = zn.timestack;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");
const json = @import("json.zig");
const vs = @import("volshape.zig");

const header = "date\tcommit\tdirty\trule\thistories\treading\truns\tcells_right\tcells_sd\twhole\n";
const history_path = "docs/history/timestack.tsv";
const view_path = "docs/view/timestack.json";

const Arm = enum { cube, now, now_past, channels };
const arm_names = [_][]const u8{ "depth, cube 3x3x3", "depth, now only", "depth, now + own past", "channels, flat 3x3" };
const side = 10;
const budgets = [_]usize{ 20, 200 };
const runs = 5;

fn recipeFor(arm: Arm, rows: usize, n_steps: usize, run: usize) Recipe {
    var r = vs.recipeFor(rows, side * side, n_steps, run);
    switch (arm) {
        .cube => {},
        .now => r.block_mask = ts.needs(.current),
        .now_past => r.block_mask = ts.needs(.memory),
        .channels => r.block_solid = null,
    }
    return r;
}

/// Whether the arm's window holds every cell the rule reads.
fn covers(arm: Arm, rule: ts.Rule) bool {
    const seen: zn.spec.Mask = switch (arm) {
        .cube, .channels => (1 << 27) - 1,
        .now => ts.needs(.current),
        .now_past => ts.needs(.memory),
    };
    return ts.needs(rule) & ~seen == 0;
}

/// Share of the test answers that are "dead".
fn allDead(s: *const ch.Set) f64 {
    var dead: usize = 0;
    for (0..s.challenge.test_rows) |row| for (s.groups) |g| {
        if (s.ty[row * s.outputs + g.start] > 0.5) dead += 1;
    };
    return @as(f64, @floatFromInt(dead)) / @as(f64, @floatFromInt(s.challenge.test_rows * s.groups.len));
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var dry = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "dry")) dry = true else {
            try out.print("usage: timestack [dry]\n", .{});
            try out.flush();
            std.process.exit(2);
        }
    }
    const n_runs: usize = if (dry) 1 else runs;
    const n_steps: usize = if (dry) vs.steps / 10 else vs.steps;
    const arms = std.enums.values(Arm);
    const n_rules = ts.rules.len;

    // Per (rule, budget, run): the same boards as depth and as channels.
    const n_keys = n_rules * budgets.len * n_runs;
    const deep = try arena.alloc(ch.Set, n_keys);
    const flat = try arena.alloc(ch.Set, n_keys);
    const keyAt = struct {
        fn f(nr: usize, li: usize, bi: usize, ri: usize) usize {
            return (li * budgets.len + bi) * nr + ri;
        }
    }.f;
    for (0..n_rules) |li| for (budgets, 0..) |b, bi| for (0..n_runs) |ri| {
        const c: ch.Challenge = .{ .kind = .history, .level = @intCast(li), .vol = .{ ts.depth, side, side }, .rows = b, .test_rows = 500, .seed = ri + 1 };
        deep[keyAt(n_runs, li, bi, ri)] = try ch.make(arena, c);
        var cc = c;
        cc.channels = true;
        flat[keyAt(n_runs, li, bi, ri)] = try ch.make(arena, cc);
    };
    const jobs = try arena.alloc(ch.Job, n_keys * arms.len);
    for (0..n_rules) |li| for (budgets, 0..) |b, bi| for (arms, 0..) |arm, ai| for (0..n_runs) |ri| {
        const k = keyAt(n_runs, li, bi, ri);
        jobs[k * arms.len + ai] = .{ .recipe = recipeFor(arm, b, n_steps, ri), .set = if (arm == .channels) &flat[k] else &deep[k] };
    };
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const outs = try arena.alloc(ch.Outcome, jobs.len);
    const st = try ch.runMany(gpa, io, jobs, 1, outs, .{ .device = dev });

    const stamp = try history.stampNow(arena, io);
    try out.print("# Time as the third axis: the next board from the last three ({d}x{d} boards)\n\n{d} runs in {d:.1} s ({s}, {s}{s}). {d} steps, {d} runs per entry, the same boards for every reading. Share of the next board's cells right, mean (sd), whole boards right in brackets; * = the reading holds every cell the rule reads.\n", .{
        side, side, jobs.len, st.wall_s, stamp.date, stamp.commit, if (stamp.dirty) ", uncommitted changes" else "", n_steps, n_runs,
    });
    var lines: std.Io.Writer.Allocating = .init(arena);
    const means = try arena.alloc(f64, n_rules * budgets.len * arms.len);
    const dead = try arena.alloc(f64, n_rules);
    for (budgets, 0..) |b, bi| {
        try out.print("\n## {d} training histories\n\n| rule | dead everywhere |", .{b});
        for (arm_names) |nm| try out.print(" {s} |", .{nm});
        try out.print("\n| --- | ---: |", .{});
        for (arms) |_| try out.print(" ---: |", .{});
        try out.print("\n", .{});
        for (ts.rules, 0..) |rule, li| {
            dead[li] = allDead(&deep[keyAt(n_runs, li, bi, 0)]);
            try out.print("| {s} | {d:.3} |", .{ rule.name(), dead[li] });
            for (arms, 0..) |arm, ai| {
                var sum: f64 = 0;
                var whole: f64 = 0;
                var ok: usize = 0;
                for (0..n_runs) |ri| {
                    const o = outs[keyAt(n_runs, li, bi, ri) * arms.len + ai];
                    if (!o.ok) continue;
                    sum += o.score.value;
                    whole += o.score.whole;
                    ok += 1;
                }
                const okf: f64 = @floatFromInt(@max(ok, 1));
                const mean = sum / okf;
                var sd: f64 = 0;
                for (0..n_runs) |ri| {
                    const o = outs[keyAt(n_runs, li, bi, ri) * arms.len + ai];
                    if (o.ok) sd += (o.score.value - mean) * (o.score.value - mean);
                }
                sd = @sqrt(sd / @max(okf - 1, 1));
                means[(li * budgets.len + bi) * arms.len + ai] = if (ok > 0) mean else std.math.nan(f64);
                try out.print(" {d:.4}{s} ({d:.4}) [{d:.2}] |", .{ mean, if (covers(arm, rule)) "*" else "", sd, whole / okf });
                try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\n", .{
                    stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", rule.name(), b, arm_names[ai], ok, mean, sd, whole / okf,
                });
            }
            try out.print("\n", .{});
        }
        try out.flush();
    }

    // Time per step, depth (cube) against channels, the spacetime rule's data.
    const k0 = keyAt(n_runs, ts.rules.len - 1, budgets.len - 1, 0);
    var times: [2][2]f64 = @splat(@splat(std.math.nan(f64)));
    try out.print("\n## Time per training step (ms), {d} histories a step\n\n| reading | weights | 1 CPU thread | card |\n| --- | ---: | ---: | ---: |\n", .{@min(budgets[budgets.len - 1], 41)});
    for ([_]Arm{ .cube, .channels }, 0..) |arm, i| {
        const set = if (arm == .channels) &flat[k0] else &deep[k0];
        var r = recipeFor(arm, budgets[budgets.len - 1], n_steps, 0);
        r.grid = set.grid;
        const s = try zn.recipe.specFor(gpa, r, set.loss(), set.inputs, set.outputs);
        defer gpa.free(@constCast(s.layers));
        for ([_]bool{ false, true }, 0..) |on_card, j| {
            if (on_card and dev == null) continue;
            var t: zn.Trainer = try .init(gpa, io, s, &.{1e-3}, 1, if (on_card) .{ .backend = .vk, .device = dev } else .{ .backend = .cpu });
            defer t.deinit();
            try t.setData(set.x, set.y, set.challenge.rows);
            times[i][j] = try zn.placement.perStep(io, &t, r.batch, 200e6) / 1e6;
        }
        try out.print("| {s} | {d} | {d:.3} | {d:.3} |\n", .{ arm_names[@backingInt(arm)], s.paramCount(), times[i][0], times[i][1] });
    }
    try out.flush();
    if (dry) return;

    const old = try history.read(arena, io, history_path);
    try history.write(io, history_path, header, old, lines.written());
    // Page data: per rule, the baseline and [budget][reading] means; the times.
    var aw: std.Io.Writer.Allocating = .init(arena);
    const vw = &aw.writer;
    try vw.print("{{\"date\":\"{s}\",\"commit\":\"{s}\",\"dirty\":{s},\"runs\":{d},\"side\":{d},\"budgets\":[{d},{d}],\"readings\":[", .{ stamp.date, stamp.commit, if (stamp.dirty) "true" else "false", n_runs, side, budgets[0], budgets[1] });
    for (arm_names, 0..) |nm, i| {
        if (i > 0) try vw.writeAll(",");
        try json.str(vw, nm);
    }
    try vw.writeAll("],\"rules\":[");
    for (ts.rules, 0..) |rule, li| {
        if (li > 0) try vw.writeAll(",");
        try vw.writeAll("{\"name\":");
        try json.str(vw, rule.name());
        try vw.print(",\"all_dead\":{d:.4},\"covers\":[", .{dead[li]});
        for (arms, 0..) |arm, ai| try vw.print("{s}{d}", .{ if (ai > 0) "," else "", @intFromBool(covers(arm, rule)) });
        try vw.writeAll("],\"results\":[");
        for (0..budgets.len) |bi| {
            if (bi > 0) try vw.writeAll(",");
            try json.floats(vw, means[(li * budgets.len + bi) * arms.len ..][0..arms.len]);
        }
        try vw.writeAll("]}");
    }
    try vw.print("],\"step_ms\":{{\"depth\":[{d:.4},{d:.4}],\"channels\":[{d:.4},{d:.4}]}}}}\n", .{ times[0][0], times[0][1], times[1][0], times[1][1] });
    try history.write(io, view_path, aw.written(), "", "");
    try out.print("\nHistory: {s}; page data: {s}\n", .{ history_path, view_path });
    try out.flush();
}
