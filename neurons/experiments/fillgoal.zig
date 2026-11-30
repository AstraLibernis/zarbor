// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A goal in Life: which starting shape fills the most? (docs/PLAN.md G1,
//! G2; owner 2026-11-30: "Give it a goal of finding which cell shape fills
//! the most".) A shape is a pattern in a 5x5 box on an empty 64x64 board;
//! its fill is the live cells after `steps` generations (src/lifefill.zig).
//!
//!   truth    every one of the 2^25 shapes run forward: the exact answer.
//!            Kept in zig-out/lifefill-STEPS.u16 for the other modes.
//!   learn    can a network predict the fill from the 25 starting cells
//!            alone? (No: 2% of the variance with 500,000 shapes.)
//!   early    how much one early number (the live cells at step 10, 20,
//!            ...) tells about the end.
//!   watch    the goal under a budget, by watching shapes grow (owner:
//!            "Did we include time and space? So it can see how it grows
//!            or fails?"). A network (blocks with a hub on the boards at
//!            steps 10 and 20, then a wall) learns from fully run random
//!            shapes to predict the end from the start of a run. Then
//!            many new shapes are run for 20 steps only (a fifth of the
//!            cost), and only those the network rates highest are run to
//!            the end. Against random picking, and against ranking the
//!            peeks by their live cells alone, at the same total cost;
//!            all judged by the truth.
//!
//!   zig build fillgoal && zig-out/bin/fillgoal truth | learn | early | watch [RUNS]

const std = @import("std");
const zn = @import("zneuro");
const lf = zn.lifefill;
const history = @import("history.zig");

pub const steps = 100;
const cache_path = std.fmt.comptimePrint("zig-out/lifefill-{d}.u16", .{steps});

/// Every shape's fill: from the cache, or computed (and cached). Caller frees.
pub fn truth(gpa: std.mem.Allocator, io: std.Io, log: *std.Io.Writer) ![]u16 {
    const fills = try gpa.alloc(u16, lf.shape_count);
    errdefer gpa.free(fills);
    const bytes = std.mem.sliceAsBytes(fills);
    const cached = history.read(gpa, io, cache_path) catch "";
    defer if (cached.len > 0) gpa.free(cached);
    if (cached.len == bytes.len) {
        @memcpy(bytes, cached);
        return fills;
    }
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(io);
    lf.fillAll(pool, steps, fills);
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    try log.print("ran all {d} shapes for {d} steps in {d:.1} s\n", .{ lf.shape_count, steps, secs });
    try log.flush();
    try history.write(io, cache_path, bytes, "", "");
    return fills;
}

fn draw(out: *std.Io.Writer, shape: u32) !void {
    for (0..lf.box) |y| {
        try out.writeAll("    ");
        for (0..lf.box) |x| try out.writeAll(if ((shape >> @intCast(y * lf.box + x)) & 1 == 1) "#" else ".");
        try out.writeAll("\n");
    }
}

fn truthMode(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const fills = try truth(gpa, io, out);
    defer gpa.free(fills);
    // The landscape: how many shapes reach each fill.
    var hist: [4097]u32 = @splat(0);
    var sum: u64 = 0;
    var best: u16 = 0;
    for (fills) |f| {
        hist[f] += 1;
        sum += f;
        best = @max(best, f);
    }
    const n: f64 = @floatFromInt(lf.shape_count);
    try out.print("# Which 5x5 starting shape fills the most? The exact answer\n\nEvery one of the {d} shapes, {d} steps on a {d}x{d} board, dead past the edge.\n\n", .{ lf.shape_count, steps, lf.side, lf.side });
    try out.print("- die out completely: {d:.1}% of shapes\n- mean fill: {d:.2} cells\n- the most: {d} cells, reached by {d} shape(s)\n", .{
        @as(f64, @floatFromInt(hist[0])) / n * 100, @as(f64, @floatFromInt(sum)) / n, best, hist[best],
    });
    // How rare a good shape is.
    try out.print("\n| fill at least | shapes | share |\n| ---: | ---: | ---: |\n", .{});
    for ([_]u16{ 1, 10, 25, 50, 75, 100, 125, 150 }) |at| {
        if (at > best) break;
        var c: u64 = 0;
        for (hist[at..]) |h| c += h;
        try out.print("| {d} | {d} | {d:.4}% |\n", .{ at, c, @as(f64, @floatFromInt(c)) / n * 100 });
    }
    // The best shape for each number of starting cells.
    try out.print("\n| starting cells | best fill | shapes that reach it |\n| ---: | ---: | ---: |\n", .{});
    var by_cells: [26]struct { best: u16 = 0, count: u32 = 0, shape: u32 = 0 } = @splat(.{});
    for (fills, 0..) |f, s| {
        const e = &by_cells[@popCount(@as(u32, @intCast(s)))];
        if (f > e.best) e.* = .{ .best = f, .count = 1, .shape = @intCast(s) } else if (f == e.best) e.count += 1;
    }
    for (by_cells, 0..) |e, cells| try out.print("| {d} | {d} | {d} |\n", .{ cells, e.best, e.count });
    // The ten best distinct patterns (turns, mirror images and shifts are one pattern).
    var cut: u16 = best;
    var above: u64 = hist[best];
    while (above < 4000 and cut > 0) {
        cut -= 1;
        above += hist[cut];
    }
    const Entry = struct { shape: u32, fill: u16 };
    var top: std.ArrayList(Entry) = .empty;
    defer top.deinit(gpa);
    for (fills, 0..) |f, s| if (f >= cut) try top.append(gpa, .{ .shape = @intCast(s), .fill = f });
    std.mem.sort(Entry, top.items, {}, struct {
        fn lt(_: void, a: Entry, b: Entry) bool {
            return a.fill > b.fill;
        }
    }.lt);
    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen.deinit(gpa);
    try out.print("\n## The ten best distinct patterns\n\n", .{});
    var shown: usize = 0;
    for (top.items) |e| {
        const name = lf.canonical(e.shape);
        if (seen.contains(name)) continue;
        try seen.put(gpa, name, {});
        try out.print("{d}. {d} cells from {d} starting cells\n", .{ shown + 1, e.fill, @popCount(e.shape) });
        try draw(out, name);
        shown += 1;
        if (shown == 10) break;
    }
    try out.flush();
}

// ---- watch: the goal under a budget, by watching shapes grow -----------------

/// Targets are the fill over this, so they sit near 0 to 4.
const fill_scale: f32 = 100;
const header = "date\tcommit\tdirty\trun\tmethod\tfull_runs\tpeeks\tcost\tbest\ttop_found\tbig_found\tr2\n";
const history_path = "docs/history/fillgoal.tsv";

/// Inputs of the start-cells-only network (`learn`): one per cell of the box.
const box_cells = lf.box * lf.box;

fn shapeRow(shape: u32, row: []f32) void {
    for (row, 0..) |*v, i| v.* = @floatFromInt((shape >> @intCast(i)) & 1);
}

/// A peek: the board at these steps, the last one where the run pauses.
const peek_at = [_]u32{ 10, 20 };
const peek_steps = peek_at[peek_at.len - 1];
/// The middle of the board a peek keeps: nothing can have left it by
/// `peek_steps` (a pattern spreads at most one cell a step).
const crop = 48;
const crop0 = (lf.side - crop) / 2;
const peek_inputs = crop * crop * peek_at.len;

comptime {
    std.debug.assert(lf.origin >= crop0 + peek_steps and lf.origin + lf.box + peek_steps <= crop0 + crop);
}

/// The boards of `shape` at `peek_at`, one channel per moment, cell-major
/// (the layout of a grid with `peek_at.len` values per cell); returns the
/// live cells at the last one.
fn peekRow(shape: u32, row: []f32) u32 {
    var a = lf.place(shape);
    var b: lf.Board = undefined;
    var step: u32 = 0;
    for (peek_at, 0..) |when, chan| {
        while (step < when) : (step += 1) {
            lf.step(&a, &b);
            a = b;
        }
        for (0..crop) |y| {
            const bits = a[crop0 + y] >> crop0;
            for (0..crop) |x| row[(y * crop + x) * peek_at.len + chan] = @floatFromInt((bits >> @intCast(x)) & 1);
        }
    }
    return lf.count(&a);
}

/// Peeks at `shapes` on the pool's threads: rows into `x` when given, and
/// through the network `s` into `preds` when given; the live cells at the
/// pause into `live`.
const Peeker = struct {
    shapes: []const u32,
    live: []u32,
    x: ?[]f32 = null,
    net: ?struct { s: zn.Spec, params: []const f32, preds: []f32, rows: [][]f32, acts: [][]f32 } = null,

    const chunk = 8;

    fn work(ctx: *anyopaque, worker: usize, start: usize, end: usize) void {
        const p: *Peeker = @ptrCast(@alignCast(ctx));
        if (p.x) |x| {
            for (start..end) |i| p.live[i] = peekRow(p.shapes[i], x[i * peek_inputs ..][0..peek_inputs]);
            return;
        }
        const net = p.net.?;
        const rows = net.rows[worker];
        var at = start;
        while (at < end) : (at += chunk) {
            const n = @min(chunk, end - at);
            for (0..n) |i| p.live[at + i] = peekRow(p.shapes[at + i], rows[i * peek_inputs ..][0..peek_inputs]);
            zn.cpu.forward(net.s, net.params, rows[0 .. n * peek_inputs], n, net.preds[at..][0..n], net.acts[worker]);
        }
    }
};

/// What a set of simulated shapes has found, judged by the truth.
const Found = struct {
    best: u16 = 0,
    /// Shapes at or above the 100th best fill.
    top: u32 = 0,
    /// Shapes filling 300 cells or more.
    big: u32 = 0,

    fn add(f: *Found, fill: u16, top_cut: u16) void {
        f.best = @max(f.best, fill);
        if (fill >= top_cut) f.top += 1;
        if (fill >= 300) f.big += 1;
    }
};

const Bits = std.bit_set.Dynamic;

/// A random shape not yet tried, marked as tried.
fn freshRandom(r: std.Random, tried: *Bits) u32 {
    while (true) {
        const s = r.uintLessThan(u32, lf.shape_count);
        if (tried.isSet(s)) continue;
        tried.set(s);
        return s;
    }
}

fn searchMode(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, n_runs: usize) !void {
    const fills = try truth(gpa, io, out);
    defer gpa.free(fills);
    // The fill of the 100th best shape, and how many shapes reach it or 300.
    var hist: [4097]u32 = @splat(0);
    for (fills) |f| hist[f] += 1;
    var top_cut: u16 = 4096;
    var top_total: u32 = 0;
    while (top_total < 100) {
        top_cut -= 1;
        top_total += hist[top_cut];
    }
    var big_total: u32 = 0;
    for (hist[300..]) |h| big_total += h;
    var best_true: u16 = 4096;
    while (hist[best_true] == 0) best_true -= 1;

    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const layers = [_]zn.spec.Layer{ .{ .width = 128, .act = .relu }, .{ .width = 128, .act = .relu }, .{ .width = 1, .act = .identity } };
    const s: zn.Spec = .{ .inputs = box_cells, .layers = &layers, .loss = .mse };
    const preds = try gpa.alloc(f32, lf.shape_count);
    defer gpa.free(preds);
    const budget = rounds * per_round;
    const x = try gpa.alloc(f32, budget * box_cells);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, budget);
    defer gpa.free(y);
    const order = try gpa.alloc(u32, budget);
    defer gpa.free(order);

    const stamp = try history.stampNow(gpa, io);
    defer gpa.free(stamp.date);
    try out.print("# A network searching for the shape that fills the most\n\n{d} rounds of {d} simulations ({d:.2}% of the {d} shapes in all); the network picks {d} a round, {d} are random. The best possible: {d} cells. \"Top\": shapes at or above the 100th best fill ({d} cells; {d} such shapes). {d} shapes fill 300 or more.\n", .{
        rounds, per_round, @as(f64, budget) / @as(f64, lf.shape_count) * 100, lf.shape_count, per_round - explore, explore, best_true, top_cut, top_total, big_total,
    });
    var lines: std.Io.Writer.Allocating = .init(gpa);
    defer lines.deinit();
    // Sums over runs, per round, for the summary.
    var sum_g: [rounds]struct { best: f64 = 0, top: f64 = 0, big: f64 = 0, r2: f64 = 0 } = @splat(.{});
    var sum_r: [rounds]struct { best: f64 = 0, top: f64 = 0, big: f64 = 0 } = @splat(.{});
    for (0..n_runs) |run| {
        var prng: std.Random.DefaultPrng = .init(1000 + run);
        const r = prng.random();
        var tried: Bits = try .initEmpty(gpa, lf.shape_count);
        defer tried.deinit(gpa);
        var rtried: Bits = try .initEmpty(gpa, lf.shape_count);
        defer rtried.deinit(gpa);
        var t: zn.cpu.Trainer = try .init(gpa, s, &.{0.002}, 50 + run, .{}, pool);
        defer t.deinit();
        var guided: Found = .{};
        var random: Found = .{};
        var n: usize = 0;
        try out.print("\n## Run {d}\n\n| simulated | guided: best | top found | 300+ found | random: best | top found | 300+ found | network's r2 on untried shapes |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{run + 1});
        for (0..rounds) |round| {
            // This round's shapes: random in the first, then the network's
            // highest among the untried and a few random ones.
            var r2: f64 = std.math.nan(f64);
            const begin = n;
            if (round > 0) {
                predictAll(pool, s, t.params[0..s.paramCount()], preds);
                // How well it predicts shapes it has not tried: a sample of them.
                var sy: f64 = 0;
                var syy: f64 = 0;
                var err: f64 = 0;
                var m: f64 = 0;
                var probe: std.Random.DefaultPrng = .init(7);
                for (0..100_000) |_| {
                    const sh = probe.random().uintLessThan(u32, lf.shape_count);
                    if (tried.isSet(sh)) continue;
                    const truth_v: f64 = @floatFromInt(fills[sh]);
                    const d = truth_v - @as(f64, preds[sh]) * fill_scale;
                    sy += truth_v;
                    syy += truth_v * truth_v;
                    err += d * d;
                    m += 1;
                }
                r2 = 1 - err / (syy - sy * sy / m);
                // A cut that keeps a little more than needed, from a sample.
                const want = per_round - explore;
                var sample: [65536]f32 = undefined;
                for (&sample, 0..) |*v, i| v.* = preds[i * (lf.shape_count / sample.len) + round];
                std.mem.sort(f32, &sample, {}, std.sort.desc(f32));
                var keep_rank: usize = @max(8, want * 3 * sample.len / lf.shape_count);
                var picked: std.ArrayList(u32) = .empty;
                defer picked.deinit(gpa);
                while (true) {
                    picked.clearRetainingCapacity();
                    const cut = sample[@min(keep_rank, sample.len - 1)];
                    for (preds, 0..) |p, sh| if (p >= cut and !tried.isSet(sh)) try picked.append(gpa, @intCast(sh));
                    if (picked.items.len >= want or keep_rank >= sample.len - 1) break;
                    keep_rank *= 2;
                }
                std.mem.sort(u32, picked.items, preds, struct {
                    fn lt(p: []f32, a: u32, b: u32) bool {
                        return p[a] > p[b];
                    }
                }.lt);
                for (picked.items[0..@min(want, picked.items.len)]) |sh| {
                    tried.set(sh);
                    order[n] = sh;
                    n += 1;
                }
            }
            while (n < begin + per_round) : (n += 1) order[n] = freshRandom(r, &tried);
            // "Simulate" them: the truth, as a run of Life would give it.
            for (order[begin..n], begin..) |sh, i| {
                shapeRow(sh, x[i * box_cells ..][0..box_cells]);
                y[i] = @as(f32, @floatFromInt(fills[sh])) / fill_scale;
                guided.add(fills[sh], top_cut);
            }
            for (0..per_round) |_| random.add(fills[freshRandom(r, &rtried)], top_cut);
            // Train on everything simulated so far, in a fresh random order.
            for (0..n) |i| {
                const j = r.uintLessThan(usize, n - i) + i;
                std.mem.swap(f32, &y[i], &y[j]);
                for (0..box_cells) |c| std.mem.swap(f32, &x[i * box_cells + c], &x[j * box_cells + c]);
            }
            t.setData(x[0 .. n * box_cells], y[0..n], n);
            var loss: [1]f32 = undefined;
            try t.train(train_steps, batch, &loss);

            try out.print("| {d} | {d} | {d} | {d} | {d} | {d} | {d} | {d:.3} |\n", .{ n, guided.best, guided.top, guided.big, random.best, random.top, random.big, r2 });
            try out.flush();
            try lines.writer.print("{s}\t{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), run + 1, n, guided.best, guided.top, guided.big, random.best, random.top, random.big, r2 });
            sum_g[round].best += @floatFromInt(guided.best);
            sum_g[round].top += @floatFromInt(guided.top);
            sum_g[round].big += @floatFromInt(guided.big);
            if (round > 0) sum_g[round].r2 += r2;
            sum_r[round].best += @floatFromInt(random.best);
            sum_r[round].top += @floatFromInt(random.top);
            sum_r[round].big += @floatFromInt(random.big);
        }
    }
    const nr: f64 = @floatFromInt(n_runs);
    try out.print("\n## Mean of {d} runs\n\n| simulated | guided: best | top found (of {d}) | 300+ found (of {d}) | random: best | top found | 300+ found | r2 |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{ n_runs, top_total, big_total });
    for (0..rounds) |round| try out.print("| {d} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.2} | {d:.1} | {d:.3} |\n", .{
        (round + 1) * per_round, sum_g[round].best / nr, sum_g[round].top / nr, sum_g[round].big / nr, sum_r[round].best / nr, sum_r[round].top / nr, sum_r[round].big / nr, sum_g[round].r2 / nr,
    });
    const old = try history.read(gpa, io, history_path);
    defer if (old.len > 0) gpa.free(old);
    try history.write(io, history_path, header, old, lines.written());
    try out.print("\nHistory: {s}\n", .{history_path});
    try out.flush();
}

// ---- learn: can the fill be predicted from the shape at all? ----------------

/// Trains on `n` random shapes with the library's own method (a held-back
/// tenth, early stopping, the best point kept) and reports the share of
/// the variance explained on 100,000 other random shapes, for the plain
/// fill and for the easier question "does it die out?".
fn learnMode(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const fills = try truth(gpa, io, out);
    defer gpa.free(fills);
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const test_n = 100_000;
    try out.print("# Can a network predict a shape's fill? Walls on the 25 cells, the library's fit (held-back tenth, early stopping)\n\n| training shapes | walls | variance of the fill explained (unseen shapes) | steps used | s |\n| ---: | --- | ---: | ---: | ---: |\n", .{});
    try out.flush();
    for ([_]usize{ 20_000, 100_000, 500_000 }) |n| for ([_][]const u32{ &.{ 128, 128 }, &.{ 512, 512 } }) |walls| {
        var prng: std.Random.DefaultPrng = .init(3);
        const r = prng.random();
        const x = try gpa.alloc(f32, (n + test_n) * box_cells);
        defer gpa.free(x);
        const y = try gpa.alloc(f32, n + test_n);
        defer gpa.free(y);
        for (0..n + test_n) |i| {
            const sh = r.uintLessThan(u32, lf.shape_count);
            shapeRow(sh, x[i * box_cells ..][0..box_cells]);
            y[i] = @as(f32, @floatFromInt(fills[sh])) / fill_scale;
        }
        var tr = try zn.recipe.train(gpa, io, .{ .layers = walls, .steps = 30_000, .batch = 256, .lr = 0.002 }, .mse, x[0 .. n * box_cells], y[0..n], box_cells, 1, n, .{ .pool = pool });
        defer tr.deinit(gpa);
        const pred = try gpa.alloc(f32, test_n);
        defer gpa.free(pred);
        try tr.predict(gpa, x[n * box_cells ..], test_n, pred);
        var sy: f64 = 0;
        var syy: f64 = 0;
        var err: f64 = 0;
        for (pred, y[n..]) |p, t| {
            sy += t;
            syy += @as(f64, t) * t;
            err += (@as(f64, p) - t) * (@as(f64, p) - t);
        }
        const r2 = 1 - err / (syy - sy * sy / test_n);
        try out.print("| {d} | {any} | {d:.3} | {d} | {d:.1} |\n", .{ n, walls, r2, tr.report.best_step, tr.secs });
        try out.flush();
    };
}

// ---- early: does watching a shape grow tell how it ends? ---------------------

/// For 200,000 random shapes: how much of the variance of the final fill
/// a straight line explains from one early number, the live cells at an
/// early step, or the width of the box the pattern covers by then.
fn earlyMode(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const fills = try truth(gpa, io, out);
    defer gpa.free(fills);
    const at = [_]u32{ 0, 5, 10, 20, 30, 50, 75 };
    const n = 200_000;
    // Per early step: sums for the squared correlation with the final fill.
    const Acc = struct {
        sx: f64 = 0,
        sxx: f64 = 0,
        sxy: f64 = 0,
        fn r2(a: @This(), cnt: f64, sy: f64, syy: f64) f64 {
            const cov = a.sxy - a.sx * sy / cnt;
            return cov * cov / ((a.sxx - a.sx * a.sx / cnt) * (syy - sy * sy / cnt));
        }
    };
    var live: [at.len]Acc = @splat(.{});
    var span: [at.len]Acc = @splat(.{});
    var sy: f64 = 0;
    var syy: f64 = 0;
    var prng: std.Random.DefaultPrng = .init(11);
    for (0..n) |_| {
        const sh = prng.random().uintLessThan(u32, lf.shape_count);
        const y: f64 = @floatFromInt(fills[sh]);
        sy += y;
        syy += y * y;
        var a = lf.place(sh);
        var b: lf.Board = undefined;
        var step: u32 = 0;
        for (at, 0..) |when, i| {
            while (step < when) : (step += 1) {
                lf.step(&a, &b);
                a = b;
            }
            const c: f64 = @floatFromInt(lf.count(&a));
            // The side of the smallest square holding every live cell.
            var rows: u64 = 0;
            var lo: usize = lf.side;
            var hi: usize = 0;
            for (a, 0..) |row, yy| if (row != 0) {
                rows |= row;
                lo = @min(lo, yy);
                hi = yy;
            };
            const tall: f64 = if (rows == 0) 0 else @floatFromInt(hi - lo + 1);
            const wide: f64 = if (rows == 0) 0 else @floatFromInt(64 - @clz(rows) - @ctz(rows));
            const w = @max(tall, wide);
            live[i].sx += c;
            live[i].sxx += c * c;
            live[i].sxy += c * y;
            span[i].sx += w;
            span[i].sxx += w * w;
            span[i].sxy += w * y;
        }
    }
    try out.print("# Does watching a shape grow tell how it ends?\n\n{d} random shapes; share of the variance of the fill at step {d} that one early number explains (a straight line).\n\n| watched up to step | cost (share of a full run) | live cells then | width of the pattern then |\n| ---: | ---: | ---: | ---: |\n", .{ n, steps });
    for (at, 0..) |when, i| try out.print("| {d} | {d}% | {d:.3} | {d:.3} |\n", .{ when, when * 100 / steps, live[i].r2(n, sy, syy), span[i].r2(n, sy, syy) });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2 and std.mem.eql(u8, args[1], "truth")) return truthMode(gpa, io, out);
    if (args.len == 2 and std.mem.eql(u8, args[1], "learn")) return learnMode(gpa, io, out);
    if (args.len == 2 and std.mem.eql(u8, args[1], "early")) return earlyMode(gpa, io, out);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "search")) {
        const n_runs = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 3;
        return searchMode(gpa, io, out, n_runs);
    }
    try out.print("usage: fillgoal truth | search [RUNS]\n", .{});
    try out.flush();
    std.process.exit(2);
}
