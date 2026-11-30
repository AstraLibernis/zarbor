// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Does a hub help? (docs/PLAN.md H2; owner 2026-11-30: "one cell in the
//! middle connected to every other cell, then all the other cells in small
//! cubes".) Rules on 8x8x8 volumes (volumes.zig): plain 3D Life (local
//! only), and three that need the whole volume: births only while under
//! 20% alive, survivors die when over 30% alive, every cell flips when the
//! total alive is odd. Four networks, each run on the same data:
//!
//! - cube: one 3x3x3 block of 16 (local only);
//! - cube + hub: the same block also reads the average of every cell;
//! - two blocks + hubs: 3x3x3 blocks of 16, 16, each reading a hub (the
//!   second hub averages the first block's features, not raw cells);
//! - wall: a dense layer of 256 over all 512 cells (sees everything, shares
//!   nothing).
//!
//! Score: share of test cells right, next to two easy answers: "dead
//! everywhere" and "unchanged" (each cell keeps its state).
//!
//!   zig build volhub && zig-out/bin/volhub [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");
const json = @import("json.zig");
const vs = @import("volshape.zig");

const header = "date\tcommit\tdirty\trule\tbudget_cells\tnetwork\truns\tcells_right\tcells_sd\twhole\n";
const history_path = "docs/history/volhub.tsv";
const view_path = "docs/view/hub.json";

const Net = enum { cube, cube_hub, two_hub, wall };
const net_names = [_][]const u8{ "cube", "cube + hub", "two blocks + hubs", "wall (dense 256)" };
const rule_levels = [_]u32{ 0, 4, 5, 6 };
const budgets = [_]usize{ 16384, 65536 };
const runs = 5;
const vol: [3]u32 = .{ 8, 8, 8 };

fn recipeFor(net: Net, vols: usize, n_steps: usize, run: usize) Recipe {
    var r = vs.recipeFor(vols, vs.cellsOf(vol), n_steps, run);
    switch (net) {
        .cube => {},
        .cube_hub => r.block_hub = true,
        .two_hub => {
            r.blocks = &.{ 16, 16 };
            r.block_hub = true;
        },
        .wall => {
            r.blocks = &.{};
            r.layers = &.{256};
        },
    }
    return r;
}

/// Share of test cells whose answer is "unchanged" (the cell keeps its state).
fn unchanged(s: *const ch.Set) f64 {
    var same: usize = 0;
    const n = s.challenge.test_rows * s.groups.len;
    for (0..n) |c| {
        if ((s.tx[c] > 0.5) == (s.ty[2 * c + 1] > 0.5)) same += 1;
    }
    return @as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(n));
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
            try out.print("usage: volhub [dry]\n", .{});
            try out.flush();
            std.process.exit(2);
        }
    }
    const n_runs: usize = if (dry) 1 else runs;
    const n_steps: usize = if (dry) vs.steps / 10 else vs.steps;
    const cells = vs.cellsOf(vol);
    const nets = std.enums.values(Net);

    const n_sets = rule_levels.len * budgets.len * n_runs;
    const sets = try arena.alloc(ch.Set, n_sets);
    for (rule_levels, 0..) |lv, li| for (budgets, 0..) |b, bi| for (0..n_runs) |ri| {
        sets[(li * budgets.len + bi) * n_runs + ri] = try ch.make(arena, .{ .kind = .volume, .level = lv, .vol = vol, .rows = b / cells, .test_rows = vs.test_cells / cells, .seed = ri + 1 });
    };
    const jobs = try arena.alloc(ch.Job, n_sets * nets.len);
    const jobAt = struct {
        fn f(nr: usize, li: usize, bi: usize, ni: usize, ri: usize) usize {
            return ((li * budgets.len + bi) * nets.len + ni) * nr + ri;
        }
    }.f;
    for (0..rule_levels.len) |li| for (budgets, 0..) |b, bi| for (nets, 0..) |net, ni| for (0..n_runs) |ri| {
        jobs[jobAt(n_runs, li, bi, ni, ri)] = .{ .recipe = recipeFor(net, b / cells, n_steps, ri), .set = &sets[(li * budgets.len + bi) * n_runs + ri] };
    };
    const outs = try arena.alloc(ch.Outcome, jobs.len);
    // Every CPU thread and the card (volumes and hubs run there since D3).
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const st = try ch.runMany(gpa, io, jobs, 1, outs, .{ .device = dev });

    const stamp = try history.stampNow(arena, io);
    try out.print("# Does a hub help? 8x8x8 volumes, {d} runs in {d:.1} s ({s}, {s}{s})\n\n{d} steps, {d} runs per entry (the same data for every network of a run). Share of test cells right, mean (sd); whole volumes right in brackets.\n", .{
        jobs.len, st.wall_s, stamp.date, stamp.commit, if (stamp.dirty) ", uncommitted changes" else "", n_steps, n_runs,
    });
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (budgets, 0..) |b, bi| {
        try out.print("\n## {d} training volumes ({d} cells)\n\n| rule | dead everywhere | unchanged |", .{ b / cells, b });
        for (net_names) |nm| try out.print(" {s} |", .{nm});
        try out.print("\n| --- | ---: | ---: |", .{});
        for (nets) |_| try out.print(" ---: |", .{});
        try out.print("\n", .{});
        for (rule_levels, 0..) |lv, li| {
            const s0 = &sets[(li * budgets.len + bi) * n_runs];
            const rule = zn.volumes.rules[lv];
            try out.print("| {s} | {d:.3} | {d:.3} |", .{ rule.name, vs.allDead(s0), unchanged(s0) });
            for (nets, 0..) |_, ni| {
                var sum: f64 = 0;
                var whole: f64 = 0;
                var ok: usize = 0;
                for (0..n_runs) |ri| {
                    const o = outs[jobAt(n_runs, li, bi, ni, ri)];
                    if (!o.ok) continue;
                    sum += o.score.value;
                    whole += o.score.whole;
                    ok += 1;
                }
                const okf: f64 = @floatFromInt(@max(ok, 1));
                const mean = sum / okf;
                var sd: f64 = 0;
                for (0..n_runs) |ri| {
                    const o = outs[jobAt(n_runs, li, bi, ni, ri)];
                    if (o.ok) sd += (o.score.value - mean) * (o.score.value - mean);
                }
                sd = @sqrt(sd / @max(okf - 1, 1));
                try out.print(" {d:.4} ({d:.4}) [{d:.2}] |", .{ mean, sd, whole / okf });
                try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\n", .{
                    stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", rule.name, b, net_names[ni], ok, mean, sd, whole / okf,
                });
            }
            try out.print("\n", .{});
        }
        try out.flush();
    }
    if (dry) return;
    const old = try history.read(arena, io, history_path);
    try history.write(io, history_path, header, old, lines.written());
    try writeView(arena, io, stamp, sets, outs, n_runs);
    try out.print("\nHistory: {s}; page data: {s}\n", .{ history_path, view_path });
    try out.flush();
}

/// docs/view/hub.json: per rule, the easy answers and each network's mean
/// share of cells right per budget.
fn writeView(arena: std.mem.Allocator, io: std.Io, stamp: history.Stamp, sets: []const ch.Set, outs: []const ch.Outcome, n_runs: usize) !void {
    const nets = std.enums.values(Net);
    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    try w.print("{{\"date\":\"{s}\",\"commit\":\"{s}\",\"dirty\":{s},\"runs\":{d},\"budgets\":[{d},{d}],\"nets\":[", .{ stamp.date, stamp.commit, if (stamp.dirty) "true" else "false", n_runs, budgets[0], budgets[1] });
    for (net_names, 0..) |nm, i| {
        if (i > 0) try w.writeAll(",");
        try json.str(w, nm);
    }
    try w.writeAll("],\"rules\":[");
    for (rule_levels, 0..) |lv, li| {
        const rule = zn.volumes.rules[lv];
        const s0 = &sets[(li * budgets.len) * n_runs];
        if (li > 0) try w.writeAll(",");
        try w.writeAll("{\"name\":");
        try json.str(w, rule.name);
        try w.print(",\"global\":{s},\"all_dead\":{d:.4},\"unchanged\":{d:.4},\"results\":[", .{ if (rule.global()) "true" else "false", vs.allDead(s0), unchanged(s0) });
        for (0..budgets.len) |bi| {
            if (bi > 0) try w.writeAll(",");
            var means: [nets.len]f64 = undefined;
            for (0..nets.len) |ni| {
                var sum: f64 = 0;
                var ok: usize = 0;
                for (0..n_runs) |ri| {
                    const o = outs[((li * budgets.len + bi) * nets.len + ni) * n_runs + ri];
                    if (o.ok) {
                        sum += o.score.value;
                        ok += 1;
                    }
                }
                means[ni] = if (ok > 0) sum / @as(f64, @floatFromInt(ok)) else std.math.nan(f64);
            }
            try json.floats(w, &means);
        }
        try w.writeAll("]}");
    }
    try w.writeAll("]}\n");
    try history.write(io, view_path, aw.written(), "", "");
}
