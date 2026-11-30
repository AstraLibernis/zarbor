// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Which 3D window learns which 3D rule? (docs/PLAN.md D2c.) The flat
//! patch test (patches, shapeproof) in volumes: four rules on 8x8x8 stacks
//! (volumes.zig: 3D Life over all 26 neighbours, and rules that read only
//! the 6 face, 12 edge or 8 corner neighbours) against seven windows (the
//! 3x3x3 cube, faces, edges, corners, slab, column, and a 5x5x5 cube).
//! A window "covers" a rule when it sees every cell the rule reads.
//!
//! Then the shape read off the trained 5x5x5 (conv.weightMap, positions
//! with at least 0.3 of the largest, conv.maskFrom) is compared with the
//! rule's own and trained alone from the same start.
//!
//! Every window of a run trains on the same data (run s: data s, network
//! 100 + s), so windows are compared pair by pair. Two training budgets: a
//! scarce one (2,048 cells, 4 volumes) and a plain one (16,384, 32).
//!
//! Writes docs/history/volwindow.tsv and docs/view/volumes.json (the data
//! of docs/view/volumes.html: these results, one learned 5x5x5 map per
//! rule slice by slice, and volshape's stack results).
//!
//!   zig build volwindow && zig-out/bin/volwindow [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const spec = zn.spec;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");
const json = @import("json.zig");
const vs = @import("volshape.zig");

const header = "date\tcommit\tdirty\trule\tbudget_cells\twindow\tcovers\truns\tcells_right\tcells_sd\twhole\n";
const history_path = "docs/history/volwindow.tsv";
const view_path = "docs/view/volumes.json";
const stacks_path = "docs/history/volshape.tsv";

const Window = struct { name: []const u8, solid: spec.Solid, k: u32 = 3 };

const windows = [_]Window{
    .{ .name = "cube 3x3x3", .solid = .cube },
    .{ .name = "faces", .solid = .faces },
    .{ .name = "edges", .solid = .edges },
    .{ .name = "corners", .solid = .corners },
    .{ .name = "slab", .solid = .slab },
    .{ .name = "column", .solid = .column },
    .{ .name = "cube 5x5x5", .solid = .cube, .k = 5 },
};
/// The 5x5x5 cube, whose weights are read.
const big = windows.len - 1;
const budgets = [_]usize{ 2048, 16384 };
const runs = 5;
const vol: [3]u32 = .{ 8, 8, 8 };
const read_cut = 0.3;
const n_rules = zn.volumes.rules.len;

fn recipeWin(win: Window, vols: usize, n_steps: usize, run: usize) Recipe {
    var r = vs.recipeFor(vols, vs.cellsOf(vol), n_steps, run);
    r.block_solid = win.solid;
    r.block_k = win.k;
    return r;
}

/// A window's mask over its own k x k x k (every position for the cube).
fn maskOf(win: Window) spec.Mask {
    const cv = win.solid.conv(1, win.k / 2);
    return cv.mask orelse (@as(spec.Mask, 1) << @intCast(cv.window())) - 1;
}

/// A mask over a (2·reach + 1)³ window as the 125 cells of the 5x5x5.
fn to125(mask: spec.Mask, reach: u32) [125]bool {
    var cells: [125]bool = @splat(false);
    const k = 2 * reach + 1;
    const off = 2 - reach;
    var p: usize = 0;
    for (0..k) |z| for (0..k) |y| for (0..k) |x| {
        if ((mask >> @intCast(p)) & 1 == 1) cells[((z + off) * 5 + y + off) * 5 + x + off] = true;
        p += 1;
    };
    return cells;
}

fn covers(win: Window, rule: zn.volumes.Rule) bool {
    const w = to125(maskOf(win), win.k / 2);
    const n = to125(rule.needs(), 1);
    for (w, n) |a, b| if (b and !a) return false;
    return true;
}

const Stat = struct { mean: f64, sd: f64, whole: f64, ok: usize };

fn stat(outs: []const ch.Outcome) Stat {
    var s: Stat = .{ .mean = 0, .sd = 0, .whole = 0, .ok = 0 };
    for (outs) |o| if (o.ok) {
        s.mean += o.score.value;
        s.whole += o.score.whole;
        s.ok += 1;
    };
    if (s.ok == 0) return .{ .mean = std.math.nan(f64), .sd = std.math.nan(f64), .whole = std.math.nan(f64), .ok = 0 };
    const n: f64 = @floatFromInt(s.ok);
    s.mean /= n;
    s.whole /= n;
    for (outs) |o| if (o.ok) {
        s.sd += (o.score.value - s.mean) * (o.score.value - s.mean);
    };
    s.sd = @sqrt(s.sd / @max(n - 1, 1));
    return s;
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
            try out.print("usage: volwindow [dry]\n", .{});
            try out.flush();
            std.process.exit(2);
        }
    }
    const n_runs: usize = if (dry) 1 else runs;
    const n_steps: usize = if (dry) vs.steps / 10 else vs.steps;
    const cells = vs.cellsOf(vol);
    const rules = zn.volumes.rules;

    // Sets per (rule, budget, run), shared by every window.
    const n_sets = n_rules * budgets.len * n_runs;
    const sets = try arena.alloc(ch.Set, n_sets);
    for (0..n_rules) |li| for (budgets, 0..) |b, bi| for (0..n_runs) |ri| {
        sets[(li * budgets.len + bi) * n_runs + ri] = try ch.make(arena, .{ .kind = .volume, .level = @intCast(li), .vol = vol, .rows = b / cells, .test_rows = vs.test_cells / cells, .seed = ri + 1 });
    };
    const Ix = struct {
        nr: usize,
        fn job(x: @This(), li: usize, bi: usize, wi: usize, ri: usize) usize {
            return ((li * budgets.len + bi) * windows.len + wi) * x.nr + ri;
        }
        fn set(x: @This(), li: usize, bi: usize, ri: usize) usize {
            return (li * budgets.len + bi) * x.nr + ri;
        }
    };
    const ix: Ix = .{ .nr = n_runs };
    const jobs = try arena.alloc(ch.Job, n_rules * budgets.len * windows.len * n_runs);
    for (0..n_rules) |li| for (budgets, 0..) |b, bi| for (windows, 0..) |win, wi| for (0..n_runs) |ri| {
        jobs[ix.job(li, bi, wi, ri)] = .{
            .recipe = recipeWin(win, b / cells, n_steps, ri),
            .set = &sets[ix.set(li, bi, ri)],
            .read_mask = if (wi == big) read_cut else null,
        };
    };
    const first = try arena.alloc(ch.Outcome, jobs.len);
    // Every CPU thread and the card (volumes run there since D3).
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const st1 = try ch.runMany(gpa, io, jobs, 1, first, .{ .device = dev });

    // The read-off shape of each 5x5x5 run, trained alone from the same start.
    const jobs2 = try arena.alloc(ch.Job, n_sets);
    for (0..n_rules) |li| for (budgets, 0..) |b, bi| for (0..n_runs) |ri| {
        var r = recipeWin(windows[big], b / cells, n_steps, ri);
        const m = first[ix.job(li, bi, big, ri)].mask;
        r.block_mask = if (m == 0) null else m;
        jobs2[ix.set(li, bi, ri)] = .{ .recipe = r, .set = &sets[ix.set(li, bi, ri)] };
    };
    const second = try arena.alloc(ch.Outcome, n_sets);
    const st2 = try ch.runMany(gpa, io, jobs2, 1, second, .{ .device = dev });

    const stamp = try history.stampNow(arena, io);
    try out.print("# Which 3D window learns which 3D rule? 8x8x8 volumes, one block of 16\n\n{d} + {d} runs in {d:.1} s ({s}, {s}{s}). {d} steps, {d} runs per entry, the same data for every window of a run.\n\nShare of test cells right, mean of runs; * = the window covers the rule (sees every cell it reads). \"read-off\": the shape read off the 5x5x5, trained alone.\n", .{
        jobs.len, jobs2.len, st1.wall_s + st2.wall_s, stamp.date, stamp.commit, if (stamp.dirty) ", uncommitted changes" else "", n_steps, n_runs,
    });
    var lines: std.Io.Writer.Allocating = .init(arena);
    const means = try arena.alloc(f64, n_rules * budgets.len * (windows.len + 1));
    for (budgets, 0..) |b, bi| {
        try out.print("\n## {d} training cells ({d} volumes)\n\n| rule | all dead |", .{ b, b / cells });
        for (windows) |win| try out.print(" {s} |", .{win.name});
        try out.print(" read-off |\n| --- | ---: |", .{});
        for (0..windows.len + 1) |_| try out.print(" ---: |", .{});
        try out.print("\n", .{});
        for (rules, 0..) |rule, li| {
            try out.print("| {s} | {d:.3} |", .{ rule.name, vs.allDead(&sets[ix.set(li, bi, 0)]) });
            for (windows, 0..) |win, wi| {
                const s = stat(first[ix.job(li, bi, wi, 0)..][0..n_runs]);
                means[(li * budgets.len + bi) * (windows.len + 1) + wi] = s.mean;
                const cov = covers(win, rule);
                try out.print(" {d:.4}{s} |", .{ s.mean, if (cov) "*" else "" });
                try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{s}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\n", .{
                    stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", rule.name, b, win.name, if (cov) "yes" else "no", s.ok, s.mean, s.sd, s.whole,
                });
            }
            const s2 = stat(second[ix.set(li, bi, 0)..][0..n_runs]);
            means[(li * budgets.len + bi) * (windows.len + 1) + windows.len] = s2.mean;
            try out.print(" {d:.4} |\n", .{s2.mean});
            try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\tread-off\t-\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\n", .{
                stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", rule.name, b, s2.ok, s2.mean, s2.sd, s2.whole,
            });
        }
        try out.flush();
    }

    // The read-off shapes against the rules' own, per run.
    try out.print("\n## Shapes read off the 5x5x5 (cells at >= {d} of the largest weight)\n\n| rule | budget | cells the rule reads | read off: exact runs | extra cells (mean) | missed cells (mean) |\n| --- | ---: | ---: | ---: | ---: | ---: |\n", .{read_cut});
    for (rules, 0..) |rule, li| for (budgets, 0..) |b, bi| {
        const need = to125(rule.needs(), 1);
        var exact: usize = 0;
        var extra: f64 = 0;
        var missed: f64 = 0;
        for (0..n_runs) |ri| {
            const got = to125(first[ix.job(li, bi, big, ri)].mask, 2);
            var e: usize = 0;
            var mi: usize = 0;
            for (got, need) |g, n| {
                if (g and !n) e += 1;
                if (n and !g) mi += 1;
            }
            if (e == 0 and mi == 0) exact += 1;
            extra += @floatFromInt(e);
            missed += @floatFromInt(mi);
        }
        const nr: f64 = @floatFromInt(n_runs);
        try out.print("| {s} | {d} | {d} | {d} of {d} | {d:.1} | {d:.1} |\n", .{ rule.name, b, @popCount(rule.needs()), exact, n_runs, extra / nr, missed / nr });
    };
    try out.flush();
    if (dry) return;

    const old = try history.read(arena, io, history_path);
    try history.write(io, history_path, header, old, lines.written());
    try writeView(gpa, arena, io, out, stamp, sets, ix.nr, means);
    try out.print("\nHistory: {s}; page data: {s}\n", .{ history_path, view_path });
    try out.flush();
}

/// docs/view/volumes.json: the windows and rules as 5x5x5 cells, the
/// result matrix, one learned 5x5x5 map per rule (run 0, plain budget:
/// trained again here; the runs are deterministic), and volshape's rows.
fn writeView(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, stamp: history.Stamp, sets: []const ch.Set, n_runs: usize, means: []const f64) !void {
    const rules = zn.volumes.rules;
    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    try w.print("{{\"date\":\"{s}\",\"commit\":\"{s}\",\"dirty\":{s},\"vol\":[8,8,8],\"steps\":{d},\"runs\":{d},\"read_cut\":{d},\"budgets\":[{d},{d}],\"windows\":[", .{
        stamp.date, stamp.commit, if (stamp.dirty) "true" else "false", vs.steps, n_runs, read_cut, budgets[0], budgets[1],
    });
    for (windows, 0..) |win, wi| {
        if (wi > 0) try w.writeAll(",");
        try w.writeAll("{\"name\":");
        try json.str(w, win.name);
        try w.writeAll(",\"cells\":");
        const c = to125(maskOf(win), win.k / 2);
        try json.bools(w, &c);
        try w.writeAll("}");
    }
    try w.writeAll("],\"rules\":[");
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    for (rules, 0..) |rule, li| {
        // Run 0 of the plain budget, the 5x5x5, trained again for its weights.
        const set = &sets[(li * budgets.len + 1) * n_runs];
        var tr = try set.train(gpa, io, recipeWin(windows[big], budgets[1] / vs.cellsOf(vol), vs.steps, 0), .{ .pool = pool });
        defer tr.deinit(gpa);
        const map = try zn.conv.weightMap(gpa, tr.spec, tr.params, 0);
        defer gpa.free(map);
        var top: f64 = 0;
        for (map) |m| top = @max(top, m);
        var shares: [125]f64 = undefined;
        for (&shares, map) |*s, m| s.* = if (top > 0) m / top else 0;
        if (li > 0) try w.writeAll(",");
        try w.writeAll("{\"name\":");
        try json.str(w, rule.name);
        try w.writeAll(",\"needs\":");
        const need = to125(rule.needs(), 1);
        try json.bools(w, &need);
        try w.print(",\"all_dead\":{d:.4},\"map\":", .{vs.allDead(set)});
        try json.floats(w, &shares);
        try w.writeAll(",\"read\":");
        const rd = to125(zn.conv.maskFrom(map, read_cut), 2);
        try json.bools(w, &rd);
        try w.writeAll(",\"results\":[");
        for (0..budgets.len) |bi| {
            if (bi > 0) try w.writeAll(",");
            try json.floats(w, means[(li * budgets.len + bi) * (windows.len + 1) ..][0 .. windows.len + 1]);
        }
        try w.writeAll("]}");
        try out.print("view: {s} map trained\n", .{rule.name});
        try out.flush();
    }
    // volshape's rows: date, stack, budget, runs, cells right, sd.
    try w.writeAll("],\"stacks\":[");
    const tsv = try history.read(arena, io, stacks_path);
    var it = std.mem.tokenizeScalar(u8, tsv, '\n');
    _ = it.next();
    var first = true;
    while (it.next()) |line| {
        var f = std.mem.splitScalar(u8, line, '\t');
        var col: [13][]const u8 = undefined;
        var n: usize = 0;
        while (f.next()) |v| : (n += 1) if (n < col.len) {
            col[n] = v;
        };
        if (n < 9) continue;
        try w.writeAll(if (first) "[" else ",[");
        try json.str(w, col[0]);
        try w.writeAll(",");
        try json.str(w, col[3]);
        try w.print(",{s},{s},{s},{s}]", .{ col[4], col[6], col[7], col[8] });
        first = false;
    }
    try w.writeAll("]}\n");
    try history.write(io, view_path, aw.written(), "", "");
}
