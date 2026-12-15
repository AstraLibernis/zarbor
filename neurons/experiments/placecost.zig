// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A learned cost model for placement: predict how long a training step
//! takes on a CPU thread and on the card from the network's shape, instead
//! of timing every new shape before a run (zneuro.runner's trials).
//!
//!   collect N   time N random job shapes exactly as the runner does before
//!               it plans (runner.timeShapes: every CPU thread busy, the
//!               card beside them) and append them to
//!               docs/history/placecost-shapes.tsv with the commit
//!   fit         train a zneuro network on the collected shapes (features
//!               of the shape -> log time per step on each device), check
//!               it on shapes it never saw against a straight line in the
//!               work per step (the kind of formula that failed in 2026-11-24)
//!
//!   zig build neurons-placecost -Doptimize=ReleaseFast && zig-out/bin/placecost collect 1500
//!   zig-out/bin/placecost fit

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const data_path = "docs/history/placecost-shapes.tsv";

/// The features of a job's shape, as the runner knows it before a run.
pub const n_features = 15;
const feature_names = [n_features][]const u8{ "batch", "card networks", "cpu networks", "params", "MACs per row", "width", "layers", "conv layers", "max channels", "cells", "inputs", "outputs", "cpu work", "card work", "conv share" };

fn lg(v: f64) f32 {
    return @floatCast(std.math.log2(@max(v, 1)));
}

/// Multiply-adds of one row's forward pass through layer `l`.
fn macs(s: zn.Spec, l: usize) f64 {
    const layer = s.layers[l];
    if (layer.conv) |cv| {
        const g = s.gridIn(l);
        return @as(f64, @floatFromInt(g.h * g.w)) * @as(f64, @floatFromInt(cv.seen() * g.c * cv.channels));
    }
    return @as(f64, @floatFromInt(s.fanIn(l))) * @as(f64, @floatFromInt(layer.width));
}

pub fn features(s: zn.Spec, batch: usize, card_pop: usize, cpu_pop: usize) [n_features]f32 {
    var total: f64 = 0;
    var conv_macs: f64 = 0;
    var n_conv: f64 = 0;
    var max_ch: f64 = 0;
    for (s.layers, 0..) |layer, l| {
        const m = macs(s, l);
        total += m;
        if (layer.conv) |cv| {
            conv_macs += m;
            n_conv += 1;
            max_ch = @max(max_ch, @as(f64, @floatFromInt(cv.channels)));
        }
    }
    const cells: f64 = if (s.grid) |g| @floatFromInt(g.h * g.w) else 0;
    const b: f64 = @floatFromInt(batch);
    return .{
        lg(b),
        lg(@floatFromInt(card_pop)),
        lg(@floatFromInt(cpu_pop)),
        lg(@floatFromInt(s.paramCount())),
        lg(total),
        lg(@floatFromInt(s.totalWidth())),
        @floatFromInt(s.layers.len),
        @floatCast(n_conv),
        lg(1 + max_ch),
        lg(1 + cells),
        lg(@floatFromInt(s.inputs)),
        lg(@floatFromInt(s.outputs())),
        lg(total * b * @as(f64, @floatFromInt(cpu_pop))),
        lg(total * b * @as(f64, @floatFromInt(card_pop))),
        @floatCast(if (total > 0) conv_macs / total else 0),
    };
}

// ---- collect -------------------------------------------------------------------

const widths = [_]u32{ 16, 32, 64, 128, 256, 512 };
const channels = [_]u32{ 2, 4, 8, 16, 32, 64 };
const batches = [_]usize{ 8, 16, 32, 64, 128, 256, 512 };

/// A random job: its recipe (owning its layer lists in `arena`), inputs,
/// outputs and seeds. Sizes kept so one card step stays small in memory.
fn randomTask(arena: std.mem.Allocator, r: std.Random) !zn.runner.Task {
    var rc: Recipe = .{ .batch = batches[r.uintLessThan(usize, batches.len)], .steps = 1000 };
    var n_in: u32 = undefined;
    var n_out: u32 = undefined;
    if (r.float(f32) < 0.55) {
        // Dense.
        n_in = @intCast(@as(u32, 1) << r.uintLessThan(u5, 9)); // 1..256
        n_out = 1 + r.uintLessThan(u32, 64);
        const depth = 1 + r.uintLessThan(usize, 4);
        const ls = try arena.alloc(u32, depth);
        for (ls) |*w| w.* = widths[r.uintLessThan(usize, widths.len)];
        rc.layers = ls;
        if (r.float(f32) < 0.25 and n_in <= 16) rc.fourier = 3;
    } else {
        // Blocks on a grid, then nothing or a small dense head.
        const side: u32 = 4 + r.uintLessThan(u32, 29); // 4..32
        rc.grid = .{ .h = side, .w = side, .c = 1 };
        n_in = side * side;
        const depth = 1 + r.uintLessThan(usize, 6);
        const bs = try arena.alloc(u32, depth);
        for (bs) |*c| c.* = channels[r.uintLessThan(usize, channels.len)];
        rc.blocks = bs;
        const ks = [_]u32{ 1, 3, 3, 5 };
        rc.block_k = ks[r.uintLessThan(usize, ks.len)];
        if (r.boolean()) {
            rc.layers = &.{};
            n_out = 2 * side * side; // one choice per cell
        } else {
            rc.layers = if (r.boolean()) &.{} else &.{64};
            n_out = 2;
        }
        // Keep one card step's activations modest.
        while (@as(u64, rc.batch) * side * side * 64 > 1 << 22 and rc.batch > 8) rc.batch /= 2;
    }
    if (r.float(f32) < 0.2) rc.ensemble = 4;
    const seed_counts = [_]usize{ 1, 3, 4 };
    const seeds = seed_counts[r.uintLessThan(usize, seed_counts.len)];
    return .{ .recipe = rc, .loss = .mse, .raw = &.{}, .y = &.{}, .n_in = n_in, .n_out = n_out, .rows = 512, .seeds = seeds };
}

fn collect(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, n: usize) !void {
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    var seed_bytes: [8]u8 = undefined;
    io.random(&seed_bytes);
    var prng: std.Random.DefaultPrng = .init(std.mem.readInt(u64, &seed_bytes, .little));
    const r = prng.random();
    const tasks = try arena.alloc(zn.runner.Task, n);
    for (tasks) |*t| t.* = try randomTask(arena, r);
    const times = try arena.alloc(zn.runner.Timing, n);
    const t0 = std.Io.Clock.awake.now(io);
    try zn.runner.timeShapes(gpa, io, tasks, .{ .device = dev }, times);
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    const stamp = try history.stampNow(arena, io);
    const old = try history.read(arena, io, data_path);
    var header: std.Io.Writer.Allocating = .init(arena);
    try header.writer.writeAll("date\tcommit\tdirty");
    for (feature_names) |f| try header.writer.print("\t{s}", .{f});
    try header.writer.writeAll("\tcpu_ns\tcard_ns\n");
    var lines: std.Io.Writer.Allocating = .init(arena);
    var kept: usize = 0;
    for (tasks, times) |t, tm| {
        if (std.math.isNan(tm.card_ns) or tm.cpu_ns <= 0) continue;
        const s = try zn.recipe.specFor(arena, t.recipe, t.loss, t.n_in, t.n_out);
        // The networks per card run, by the runner's own rule (groups on).
        // Rows collected before 2026-11-29 recorded the seeds for ensembles.
        const card_pop = zn.runner.cardPopulation(t, true);
        const f = features(s, t.recipe.batch, card_pop, t.recipe.ensemble);
        try lines.writer.print("{s}\t{s}\t{s}", .{ stamp.date, stamp.commit, stamp.yesNo() });
        for (f) |v| try lines.writer.print("\t{d:.4}", .{v});
        try lines.writer.print("\t{d:.0}\t{d:.0}\n", .{ tm.cpu_ns, tm.card_ns });
        kept += 1;
    }
    try history.write(io, data_path, header.written(), old, lines.written());
    try out.print("Timed {d} shapes in {d:.1} s ({d} kept); appended to {s} (commit {s}{s}).\n", .{ n, secs, kept, data_path, stamp.commit, stamp.note() });
}

/// How repeatable are the trials? The same N shapes timed twice: the
/// spread between the two is the floor no cost model can go below.
fn repeat(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, n: usize) !void {
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(99);
    const r = prng.random();
    const tasks = try arena.alloc(zn.runner.Task, n);
    for (tasks) |*t| t.* = try randomTask(arena, r);
    const a = try arena.alloc(zn.runner.Timing, n);
    const b = try arena.alloc(zn.runner.Timing, n);
    try zn.runner.timeShapes(gpa, io, tasks, .{ .device = dev }, a);
    try zn.runner.timeShapes(gpa, io, tasks, .{ .device = dev }, b);
    const pc = try arena.alloc(f64, n);
    const tc = try arena.alloc(f64, n);
    const pk = try arena.alloc(f64, n);
    const tk = try arena.alloc(f64, n);
    var flips: usize = 0;
    for (a, b, tasks, 0..) |x, y, t, i| {
        pc[i] = @log(x.cpu_ns);
        tc[i] = @log(y.cpu_ns);
        pk[i] = @log(x.card_ns);
        tk[i] = @log(y.card_ns);
        const cards: f64 = @floatFromInt(t.seeds);
        flips += @intFromBool((x.card_ns < x.cpu_ns * cards) != (y.card_ns < y.cpu_ns * cards));
    }
    const sc = try stats(arena, pc, tc);
    const sk = try stats(arena, pk, tk);
    try out.print("# The same {d} shapes timed twice\n\n| | CPU thread | card |\n| --- | ---: | ---: |\n| median difference | {d:.0}% | {d:.0}% |\n| within 25% / within 2x | {d:.2} / {d:.2} | {d:.2} / {d:.2} |\n\nThe faster device changed between the two timings for {d} of {d} shapes.\n", .{ n, 100 * sc.median_err, 100 * sk.median_err, sc.within25, sc.within2x, sk.within25, sk.within2x, flips, n });
}

// ---- fit -----------------------------------------------------------------------

const Row = struct { f: [n_features]f32, cpu: f64, card: f64 };

fn readRows(arena: std.mem.Allocator, io: std.Io) ![]Row {
    const text = try history.read(arena, io, data_path);
    var rows: std.ArrayList(Row) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    _ = lines.next();
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        var it = std.mem.splitScalar(u8, line, '\t');
        for (0..3) |_| _ = it.next();
        var row: Row = undefined;
        var ok = true;
        for (&row.f) |*v| v.* = std.fmt.parseFloat(f32, it.next() orelse "") catch blk: {
            ok = false;
            break :blk 0;
        };
        row.cpu = std.fmt.parseFloat(f64, it.next() orelse "") catch 0;
        row.card = std.fmt.parseFloat(f64, it.next() orelse "") catch 0;
        if (ok and row.cpu > 0 and row.card > 0) try rows.append(arena, row);
    }
    return rows.items;
}

/// Least squares of ln t on log2 work: the straight-line baseline.
const Line = struct {
    a: f64,
    b: f64,
    fn fit(xs: []const f64, ys: []const f64) Line {
        var mx: f64 = 0;
        var my: f64 = 0;
        for (xs, ys) |x, y| {
            mx += x;
            my += y;
        }
        const n: f64 = @floatFromInt(xs.len);
        mx /= n;
        my /= n;
        var sxy: f64 = 0;
        var sxx: f64 = 0;
        for (xs, ys) |x, y| {
            sxy += (x - mx) * (y - my);
            sxx += (x - mx) * (x - mx);
        }
        const b = if (sxx > 0) sxy / sxx else 0;
        return .{ .a = my - b * mx, .b = b };
    }
    fn at(l: Line, x: f64) f64 {
        return l.a + l.b * x;
    }
};

const Stats = struct { median_err: f64, within25: f64, within2x: f64 };

/// Errors of predicted ln times against measured ones.
fn stats(arena: std.mem.Allocator, pred: []const f64, truth: []const f64) !Stats {
    const e = try arena.alloc(f64, pred.len);
    var w25: usize = 0;
    var w2: usize = 0;
    for (pred, truth, e) |p, t, *x| {
        x.* = @abs(p - t);
        w25 += @intFromBool(x.* < @log(1.25));
        w2 += @intFromBool(x.* < @log(2.0));
    }
    std.mem.sort(f64, e, {}, std.sort.asc(f64));
    const n: f64 = @floatFromInt(pred.len);
    return .{ .median_err = @exp(e[e.len / 2]) - 1, .within25 = @as(f64, @floatFromInt(w25)) / n, .within2x = @as(f64, @floatFromInt(w2)) / n };
}

fn fit(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const rows = try readRows(arena, io);
    if (rows.len < 50) {
        try out.print("Only {d} shapes in {s}; collect more first.\n", .{ rows.len, data_path });
        return;
    }
    // A fixed split: every fourth shape is held back, never trained on.
    var train_n: usize = 0;
    for (0..rows.len) |i| train_n += @intFromBool(i % 4 != 0);
    const test_n = rows.len - train_n;
    const x = try arena.alloc(f32, train_n * n_features);
    const y = try arena.alloc(f32, train_n * 2);
    const tx = try arena.alloc(f32, test_n * n_features);
    var tcpu = try arena.alloc(f64, test_n);
    var tcard = try arena.alloc(f64, test_n);
    // Targets standardised (ln ns, mean 0, sd 1) for the network.
    var mean: [2]f64 = .{ 0, 0 };
    for (rows) |rw| {
        mean[0] += @log(rw.cpu);
        mean[1] += @log(rw.card);
    }
    for (&mean) |*m| m.* /= @floatFromInt(rows.len);
    var sd: [2]f64 = .{ 0, 0 };
    for (rows) |rw| {
        sd[0] += (@log(rw.cpu) - mean[0]) * (@log(rw.cpu) - mean[0]);
        sd[1] += (@log(rw.card) - mean[1]) * (@log(rw.card) - mean[1]);
    }
    for (&sd) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(rows.len)));
    var ti: usize = 0;
    var vi: usize = 0;
    for (rows, 0..) |rw, i| {
        if (i % 4 != 0) {
            @memcpy(x[ti * n_features ..][0..n_features], &rw.f);
            y[2 * ti] = @floatCast((@log(rw.cpu) - mean[0]) / sd[0]);
            y[2 * ti + 1] = @floatCast((@log(rw.card) - mean[1]) / sd[1]);
            ti += 1;
        } else {
            @memcpy(tx[vi * n_features ..][0..n_features], &rw.f);
            tcpu[vi] = @log(rw.cpu);
            tcard[vi] = @log(rw.card);
            vi += 1;
        }
    }
    const t0 = std.Io.Clock.awake.now(io);
    const rc: Recipe = .{ .layers = &.{ 128, 128 }, .steps = 20_000, .batch = 64, .ensemble = 4 };
    var tr = try zn.recipe.train(gpa, io, rc, .mse, x, y, n_features, 2, train_n, .{});
    defer tr.deinit(gpa);
    const train_s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pred = try arena.alloc(f32, test_n * 2);
    const t1 = std.Io.Clock.awake.now(io);
    try tr.predict(gpa, tx, test_n, pred);
    const pred_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e3 / @as(f64, @floatFromInt(test_n));
    const pc = try arena.alloc(f64, test_n);
    const pk = try arena.alloc(f64, test_n);
    for (0..test_n) |i| {
        pc[i] = pred[2 * i] * sd[0] + mean[0];
        pk[i] = pred[2 * i + 1] * sd[1] + mean[1];
    }
    // The straight line: ln t against log2 of the work per step.
    const wx_c = try arena.alloc(f64, train_n);
    const wx_k = try arena.alloc(f64, train_n);
    const wy_c = try arena.alloc(f64, train_n);
    const wy_k = try arena.alloc(f64, train_n);
    for (0..train_n) |i| {
        wx_c[i] = x[i * n_features + 12];
        wx_k[i] = x[i * n_features + 13];
        wy_c[i] = y[2 * i] * sd[0] + mean[0];
        wy_k[i] = y[2 * i + 1] * sd[1] + mean[1];
    }
    const line_c = Line.fit(wx_c, wy_c);
    const line_k = Line.fit(wx_k, wy_k);
    const lc = try arena.alloc(f64, test_n);
    const lk = try arena.alloc(f64, test_n);
    for (0..test_n) |i| {
        lc[i] = line_c.at(tx[i * n_features + 12]);
        lk[i] = line_k.at(tx[i * n_features + 13]);
    }
    // Device choice: does the card train the task's networks faster than a
    // CPU thread trains them one after another?
    var right_net: usize = 0;
    var right_line: usize = 0;
    var card_wins: usize = 0;
    for (0..test_n) |i| {
        const cards: f64 = std.math.exp2(tx[i * n_features + 1]);
        const truth = tcard[i] < tcpu[i] + @log(cards);
        card_wins += @intFromBool(truth);
        right_net += @intFromBool((pk[i] < pc[i] + @log(cards)) == truth);
        right_line += @intFromBool((lk[i] < lc[i] + @log(cards)) == truth);
    }
    const sn_c = try stats(arena, pc, tcpu);
    const sn_k = try stats(arena, pk, tcard);
    const sl_c = try stats(arena, lc, tcpu);
    const sl_k = try stats(arena, lk, tcard);
    const nf: f64 = @floatFromInt(test_n);
    try out.print("# Placement cost model\n\n{d} shapes timed ({d} trained on, {d} held back and never seen). The network: features of the shape -> ln ns per step on a CPU thread (all threads busy) and on the card; 128,128, ensemble of 4, trained in {d:.1} s; {d:.1} us per prediction. The line: ln ns against log2 of the work per step (MACs x batch x networks).\n\n", .{ rows.len, train_n, test_n, train_s, pred_us });
    try out.print("| on the {d} unseen shapes | network | straight line |\n| --- | ---: | ---: |\n", .{test_n});
    try out.print("| CPU thread: median error | {d:.0}% | {d:.0}% |\n", .{ 100 * sn_c.median_err, 100 * sl_c.median_err });
    try out.print("| CPU thread: within 25% / within 2x | {d:.2} / {d:.2} | {d:.2} / {d:.2} |\n", .{ sn_c.within25, sn_c.within2x, sl_c.within25, sl_c.within2x });
    try out.print("| card: median error | {d:.0}% | {d:.0}% |\n", .{ 100 * sn_k.median_err, 100 * sl_k.median_err });
    try out.print("| card: within 25% / within 2x | {d:.2} / {d:.2} | {d:.2} / {d:.2} |\n", .{ sn_k.within25, sn_k.within2x, sl_k.within25, sl_k.within2x });
    try out.print("| card or a thread: the faster one picked | {d:.3} | {d:.3} |\n", .{ @as(f64, @floatFromInt(right_net)) / nf, @as(f64, @floatFromInt(right_line)) / nf });
    try out.print("\n(The card is the faster one for {d:.0}% of the unseen shapes.)\n", .{100 * @as(f64, @floatFromInt(card_wins)) / nf});
}

pub fn main(init: std.process.Init) !void {
    version.answer(init, "placecost");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "collect")) {
        try collect(gpa, arena, io, out, try std.fmt.parseInt(usize, args[2], 10));
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "fit")) {
        try fit(gpa, arena, io, out);
    } else if (args.len >= 3 and std.mem.eql(u8, args[1], "repeat")) {
        try repeat(gpa, arena, io, out, try std.fmt.parseInt(usize, args[2], 10));
    } else try out.print("usage: placecost collect N | fit | repeat N\n", .{});
    try out.flush();
}

test {
    _ = history;
}
