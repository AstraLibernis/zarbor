// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! L4: does each new training ability help? Three problems whose true
//! answer is known, each scored on a separate clean test set the training
//! never sees. Every setting runs with the same method as `zneuro train`
//! (shuffle, 10% held back, early stopping, best point kept), changing one
//! thing from the baseline. Five seeds each; runs go in parallel, one
//! thread per run.
//!
//!   zig build l4 -Doptimize=ReleaseFast

const std = @import("std");
const zn = @import("zneuro");
const Allocator = std.mem.Allocator;

const Problem = enum {
    /// Two interleaved spirals, three turns each: which arm is a point on?
    /// Score: share of test points right.
    spirals,
    /// y = sin(2·x0)·x1 + x2², x in [-1,1]^5 (two inputs unused); only 300
    /// training rows, with noise of sd 0.3. Score: test error against the
    /// true function (mean squared). Tests over-learning.
    noisy,
    /// y = x0·x1 + sin(pi·x2)·x3, 20,000 clean rows. Score: test error
    /// (mean squared). Tests how finely training settles.
    smooth,
};

const Setting = struct {
    name: []const u8,
    act: zn.spec.Activation = .relu,
    opt: zn.spec.Adam = .{},
    schedule: zn.fit.Schedule = .constant,
    lr: f32 = 0.003,
    holdout: f32 = 0.1,
};

const settings = [_]Setting{
    .{ .name = "baseline (relu, adam, lr 0.003)" },
    .{ .name = "no early stopping", .holdout = 0 },
    .{ .name = "tanh", .act = .tanh },
    .{ .name = "leaky_relu", .act = .leaky_relu },
    .{ .name = "sigmoid", .act = .sigmoid },
    .{ .name = "softplus", .act = .softplus },
    .{ .name = "elu", .act = .elu },
    .{ .name = "weight decay 0.01", .opt = .{ .weight_decay = 0.01 } },
    .{ .name = "weight decay 0.1", .opt = .{ .weight_decay = 0.1 } },
    .{ .name = "weight decay 1", .opt = .{ .weight_decay = 1 } },
    .{ .name = "dropout 0.1", .opt = .{ .dropout = 0.1 } },
    .{ .name = "dropout 0.3", .opt = .{ .dropout = 0.3 } },
    .{ .name = "momentum, lr 0.01", .opt = .{ .method = .momentum }, .lr = 0.01 },
    .{ .name = "momentum, lr 0.03", .opt = .{ .method = .momentum }, .lr = 0.03 },
    .{ .name = "step schedule (x0.5 every 4000)", .schedule = .{ .step = .{ .every = 4000 } } },
    .{ .name = "cosine schedule", .schedule = .{ .cosine = .{} } },
    .{ .name = "cosine, no early stopping", .schedule = .{ .cosine = .{} }, .holdout = 0 },
};

const seeds = 5;
const steps = 20_000;
const test_rows = 5000;

const Data = struct {
    x: []f32,
    y: []f32,
    rows: usize,
    tx: []f32,
    ty: []f32,
    spec_inputs: u32,
    outputs: u32,
};

fn spiral(r: std.Random, x: []f32, y: []f32) void {
    const arm = r.boolean();
    const t = r.float(f32); // 0 centre .. 1 edge
    const turn: f32 = if (arm) std.math.pi else 0;
    const ang = t * 3 * 2 * std.math.pi + turn;
    x[0] = t * @cos(ang);
    x[1] = t * @sin(ang);
    y[0] = if (arm) 0 else 1;
    y[1] = if (arm) 1 else 0;
}

fn noisyTruth(x: []const f32) f32 {
    return @sin(2 * x[0]) * x[1] + x[2] * x[2];
}

fn smoothTruth(x: []const f32) f32 {
    return x[0] * x[1] + @sin(std.math.pi * x[2]) * x[3];
}

/// The problem's training and test rows (fixed: seed 1 for every setting).
fn makeData(gpa: Allocator, p: Problem) !Data {
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    const xin: u32, const yout: u32, const rows: usize = switch (p) {
        .spirals => .{ 2, 2, 2000 },
        .noisy => .{ 5, 1, 300 },
        .smooth => .{ 4, 1, 20_000 },
    };
    const x = try gpa.alloc(f32, rows * xin);
    const y = try gpa.alloc(f32, rows * yout);
    const tx = try gpa.alloc(f32, test_rows * xin);
    const ty = try gpa.alloc(f32, test_rows * yout);
    for ([_]bool{ false, true }) |is_test| {
        const n = if (is_test) test_rows else rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        for (0..n) |i| {
            const xr = xs[i * xin ..][0..xin];
            const yr = ys[i * yout ..][0..yout];
            switch (p) {
                .spirals => spiral(r, xr, yr),
                .noisy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = noisyTruth(xr) + if (is_test) 0 else 0.3 * r.floatNorm(f32);
                },
                .smooth => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = smoothTruth(xr);
                },
            }
        }
    }
    return .{ .x = x, .y = y, .rows = rows, .tx = tx, .ty = ty, .spec_inputs = xin, .outputs = yout };
}

const Result = struct { score: f64 = std.math.nan(f64), steps: usize = 0, secs: f64 = 0 };

const Job = struct {
    gpa: Allocator,
    io: std.Io,
    data: *const [3]Data,
    results: []Result,
    patience: u8,
    next: std.atomic.Value(usize) = .init(0),

    fn total(_: *const Job) usize {
        return 3 * settings.len * seeds;
    }

    fn work(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.total()) return;
            job.results[i] = job.one(i) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    /// Run i: problem i / (settings * seeds), then setting, then seed.
    fn one(job: *Job, i: usize) !Result {
        const prob: Problem = @fromBackingInt(@as(u2, @intCast(i / (settings.len * seeds))));
        const st = settings[(i / seeds) % settings.len];
        const seed: u64 = i % seeds;
        const d = &job.data[@backingInt(prob)];
        const groups = [_]zn.spec.Group{.{ .start = 0, .len = 2 }};
        const width: u32 = if (prob == .noisy) 128 else 64;
        const layers = [_]zn.spec.Layer{ .{ .width = width, .act = st.act }, .{ .width = width, .act = st.act }, .{ .width = d.outputs, .act = .identity } };
        const s: zn.Spec = .{ .inputs = d.spec_inputs, .layers = &layers, .loss = if (prob == .spirals) .{ .softmax_groups = &groups } else .mse };

        // fit shuffles in place and the trainer borrows the rows: own copies.
        const x = try job.gpa.dupe(f32, d.x);
        defer job.gpa.free(x);
        const y = try job.gpa.dupe(f32, d.y);
        defer job.gpa.free(y);
        const lr = [_]f32{st.lr};
        var t: zn.Trainer = try .init(job.gpa, job.io, s, &lr, 100 + seed, .{ .backend = .cpu, .adam = st.opt });
        defer t.deinit();
        const t0 = std.Io.Clock.awake.now(job.io);
        const rep = try zn.fit.fit(job.gpa, &t, x, y, d.rows, .{
            .steps = steps,
            .batch = 32,
            .seed = seed,
            .holdout = st.holdout,
            .check_every = 100,
            .patience = job.patience,
            .schedule = st.schedule,
            .lr = &lr,
        });
        const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(job.io)).nanoseconds)) / 1e9;

        const params = try job.gpa.alloc(f32, s.paramCount());
        defer job.gpa.free(params);
        try t.readParams(params);
        const out = try job.gpa.alloc(f32, test_rows * d.outputs);
        defer job.gpa.free(out);
        const acts = try job.gpa.alloc(f32, s.totalWidth());
        defer job.gpa.free(acts);
        zn.cpu.forward(s, params, d.tx, test_rows, out, acts);
        var score: f64 = 0;
        for (0..test_rows) |r| {
            switch (prob) {
                .spirals => {
                    const said = out[2 * r + 1] > out[2 * r];
                    const truth = d.ty[2 * r + 1] > d.ty[2 * r];
                    if (said == truth) score += 1;
                },
                .noisy, .smooth => {
                    const e: f64 = out[r] - d.ty[r];
                    score += e * e;
                },
            }
        }
        return .{ .score = score / test_rows, .steps = rep.steps, .secs = secs };
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;

    var data: [3]Data = undefined;
    for (&data, 0..) |*d, p| d.* = try makeData(arena, @fromBackingInt(@as(u2, @intCast(p))));

    // Optional argument: early-stopping patience in checks of 100 steps
    // (default: fit's).
    const args = try init.minimal.args.toSlice(arena);
    const patience: u8 = if (args.len > 1) try std.fmt.parseInt(u8, args[1], 10) else (zn.fit.Options{ .steps = 0 }).patience;
    try out.print("patience {d} checks of 100 steps\n", .{patience});
    var job: Job = .{ .gpa = gpa, .io = init.io, .data = &data, .results = undefined, .patience = patience };
    job.results = try arena.alloc(Result, job.total());
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    // One piece per worker; each pulls runs from the shared counter, so it
    // is right however the pieces are handed out.
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

    for (0..3) |p| {
        const prob: Problem = @fromBackingInt(@as(u2, @intCast(p)));
        const what = if (prob == .spirals) "test share right (higher is better)" else "test error vs truth, mean squared (lower is better)";
        try out.print("\n## {t}: {s}\n\n| setting | mean | sd | min | max | steps | s per run |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{ prob, what });
        for (settings, 0..) |st, k| {
            const rs = job.results[(p * settings.len + k) * seeds ..][0..seeds];
            var sum: f64 = 0;
            var lo = std.math.inf(f64);
            var hi = -std.math.inf(f64);
            var st_sum: f64 = 0;
            var secs: f64 = 0;
            for (rs) |r| {
                sum += r.score;
                lo = @min(lo, r.score);
                hi = @max(hi, r.score);
                st_sum += @floatFromInt(r.steps);
                secs += r.secs;
            }
            const mean = sum / seeds;
            var v: f64 = 0;
            for (rs) |r| v += (r.score - mean) * (r.score - mean);
            const sd = @sqrt(v / (seeds - 1));
            try out.print("| {s} | {d:.5} | {d:.5} | {d:.5} | {d:.5} | {d:.0} | {d:.2} |\n", .{ st.name, mean, sd, lo, hi, st_sum / seeds, secs / seeds });
        }
    }
    try out.print("\n{d} runs, {d:.1} s wall on {d} threads\n", .{ job.total(), wall, pool.workerCount() });
    try out.flush();
}
