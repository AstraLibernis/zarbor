// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One way to train, whatever the data: shuffle, hold a part back, train in
//! chunks, check the held-back error after each chunk, stop when it has not
//! improved for `patience` checks, and (optionally) end at the best checked
//! point. Only the data and the targets change between problems.
//!
//! Measured in zweave (docs/archive/PLAN-2026-11-30.md, "What users taught it"): three times
//! the training per round over-learned and fell from 77% to 65% of moves
//! right on a solved game; the same budget with this early stopping reached
//! 82-84% and finished fastest.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Trainer = @import("trainer.zig").Trainer;
const data = @import("data.zig");
const eval = @import("eval.zig");

/// What the tests below use, imported directly (not through root.zig, which
/// imports this file: no import cycle).
const test_imports = struct {
    const spec = @import("spec.zig");
    const Spec = spec.Spec;
    const trainer = @import("trainer.zig");
};

pub const Options = struct {
    /// The most training steps (nudges).
    steps: usize,
    batch: usize = 32,
    /// Shuffle the rows (in place) before splitting and training. Training
    /// takes batches in storage order, so ordered rows need this.
    shuffle: bool = true,
    seed: u64 = 0,
    /// Share of the rows held back to watch (0: no early stopping, train
    /// all `steps`).
    holdout: f32 = 0,
    /// Steps between checks of the held-back error.
    check_every: usize = 100,
    /// Stop after this many checks in a row without a new best. With
    /// keep_best a longer wait costs only time; a short one stops on
    /// plateaus (docs/archive/PLAN-2026-11-30.md: L4 moved 3 to 20; the gradients sweep found
    /// 50 best or equal on all 8 challenges, for 1.6x the time).
    patience: u8 = 50,
    /// End at the best checked point (restores the trainer's state there),
    /// not at the last.
    keep_best: bool = true,
    /// How the learning rate changes over the run (applied every
    /// `check_every` steps). Needs `lr`.
    schedule: Schedule = .constant,
    /// The learning rates the trainer was made with, one per network: the
    /// schedule scales these. Required unless the schedule is constant, and
    /// with `independent`.
    lr: ?[]const f32 = null,
    /// Each network of a population is its own run: it keeps its own best
    /// point and stops on its own patience (frozen at learning rate 0 while
    /// the others go on), and with keep_best ends at its own best
    /// parameters. Off: the population stops together on its best member.
    /// This lets several runs (seeds, say) share one trainer, so the card
    /// gets one big step instead of many small ones (docs/archive/PLAN-2026-11-30.md, "What
    /// fills the card").
    independent: bool = false,
    /// With `independent`: filled with each network's best step.
    best_steps: ?[]usize = null,
    /// With `independent`: filled with each network's best held-back loss.
    held_losses: ?[]f32 = null,
    /// Checked after every `check_every` steps: once set, fit stops and
    /// returns error.Canceled (zneuro.runner cancels the slower copy of a
    /// run it started twice).
    cancel: ?*const std.atomic.Value(bool) = null,
    /// Set to the steps done after every chunk, for another thread to
    /// read (zneuro.runner: how far a run is, rather than an estimate).
    progress: ?*std.atomic.Value(u64) = null,
};

/// Reports progress, then whether to stop.
fn canceled(opts: Options, steps: usize) bool {
    if (opts.progress) |p| p.store(steps, .monotonic);
    const c = opts.cancel orelse return false;
    return c.load(.monotonic);
}

pub const Schedule = union(enum) {
    constant,
    /// Multiply the rate by `factor` every `every` steps.
    step: struct { every: usize, factor: f32 = 0.5 },
    /// Follow half a cosine from the full rate down to `min_frac` of it
    /// over all the steps.
    cosine: struct { min_frac: f32 = 0 },

    /// The share of the starting rate at step `s` of `total`.
    pub fn factor(sc: Schedule, s: usize, total: usize) f32 {
        return switch (sc) {
            .constant => 1,
            .step => |st| std.math.pow(f32, st.factor, @floatFromInt(s / @max(1, st.every))),
            .cosine => |c| blk: {
                const u = @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(@max(1, total)));
                break :blk c.min_frac + (1 - c.min_frac) * 0.5 * (1 + @cos(std.math.pi * u));
            },
        };
    }
};

pub const Report = struct {
    steps: usize,
    stopped_early: bool,
    /// Step of the best check (or `steps` without early stopping).
    best_step: usize,
    /// Held-back loss of the best network at the best check (NaN without
    /// early stopping).
    held_loss: f32,
    /// Loss on the training part at the end, network 0.
    train_loss: f32,
};

/// Trains `t` on `rows` rows. x and y are shuffled in place and stay in use
/// by the trainer (the CPU backend borrows them), so keep them alive while
/// the trainer trains on them.
pub fn fit(gpa: Allocator, t: *Trainer, x: []f32, y: []f32, rows: usize, opts: Options) !Report {
    // Zero here would train nothing, or never advance (check_every with a
    // schedule and no held-back part looped forever).
    if (opts.batch == 0 or opts.check_every == 0 or opts.patience == 0) return error.BadValue;
    if (!(opts.holdout >= 0 and opts.holdout < 1)) return error.BadValue;
    const s = t.spec();
    const xw = s.inputs;
    const yw = s.outputs();
    if (opts.shuffle) {
        var prng: std.Random.DefaultPrng = .init(opts.seed);
        data.shuffle(prng.random(), x, y, xw, yw, rows);
    }
    const sp = data.split(x, y, xw, yw, rows, opts.holdout);
    if (sp.train_rows == 0) return error.NoTrainingRows;
    try t.setData(sp.train_x, sp.train_y, sp.train_rows);
    const pop = t.population();
    const last = try gpa.alloc(f32, pop);
    defer gpa.free(last);
    const params = try gpa.alloc(f32, pop * s.paramCount());
    defer gpa.free(params);

    var rep: Report = .{ .steps = 0, .stopped_early = false, .best_step = 0, .held_loss = std.math.nan(f32), .train_loss = 0 };
    const watching = opts.holdout > 0 and sp.held_rows > 0;
    const scheduled = opts.schedule != .constant;
    if (scheduled and (opts.lr == null or opts.lr.?.len != pop)) return error.ScheduleNeedsLr;
    const independent = opts.independent and watching;
    if (independent and (opts.lr == null or opts.lr.?.len != pop)) return error.IndependentNeedsLr;
    const scaled = try gpa.alloc(f32, pop);
    defer gpa.free(scaled);
    const held = try gpa.alloc(f32, pop);
    defer gpa.free(held);
    if (!watching and !scheduled) {
        // One call, or chunks when it may be canceled or is watched.
        const chunk = if (opts.cancel != null or opts.progress != null) @max(opts.check_every, 1) else @max(opts.steps, 1);
        while (rep.steps < opts.steps) {
            if (canceled(opts, rep.steps)) return error.Canceled;
            const n = @min(chunk, opts.steps - rep.steps);
            try t.train(n, opts.batch, last);
            rep.steps += n;
        }
        rep.best_step = opts.steps;
    } else if (independent) {
        try fitIndependent(gpa, t, opts, &rep, sp, params, last, held, scaled);
    } else {
        if (watching) try t.setEvalData(sp.held_x, sp.held_y, sp.held_rows);
        var best_state: ?@import("trainer.zig").State = null;
        defer if (best_state) |*st| st.deinit(gpa);
        var best = std.math.inf(f32);
        var misses: u8 = 0;
        while (rep.steps < opts.steps and misses < opts.patience) {
            const chunk = @min(opts.check_every, opts.steps - rep.steps);
            if (scheduled) {
                const f = opts.schedule.factor(rep.steps, opts.steps);
                for (scaled, opts.lr.?) |*o, base| o.* = base * f;
                try t.setLr(scaled);
            }
            try t.train(chunk, opts.batch, last);
            rep.steps += chunk;
            if (canceled(opts, rep.steps)) return error.Canceled;
            if (!watching) {
                rep.best_step = rep.steps;
                continue;
            }
            // The population's best member (NaN never wins).
            try t.evalLoss(held);
            var h = std.math.inf(f32);
            for (held) |l| if (l < h) {
                h = l;
            };
            if (h < best) {
                best = h;
                misses = 0;
                rep.best_step = rep.steps;
                if (opts.keep_best) {
                    if (best_state) |*st| try t.save(st) else best_state = try t.snapshot(gpa);
                }
            } else misses += 1;
        }
        rep.stopped_early = rep.steps < opts.steps;
        if (watching) {
            rep.held_loss = best;
            if (opts.keep_best) if (best_state) |*st| try t.restore(st);
        }
    }
    // Network 0's loss on the training part, scored where the trainer runs.
    try t.setEvalData(sp.train_x, sp.train_y, sp.train_rows);
    try t.evalLoss(held);
    rep.train_loss = held[0];
    return rep;
}

/// The `independent` loop: per network best, patience and freeze.
fn fitIndependent(gpa: Allocator, t: *Trainer, opts: Options, rep: *Report, sp: data.Split, params: []f32, last: []f32, held: []f32, scaled: []f32) !void {
    const pop = t.population();
    const pc = t.spec().paramCount();
    const base = opts.lr.?;
    const best = try gpa.alloc(f32, pop);
    defer gpa.free(best);
    @memset(best, std.math.inf(f32));
    const misses = try gpa.alloc(u8, pop);
    defer gpa.free(misses);
    @memset(misses, 0);
    const best_step = try gpa.alloc(usize, pop);
    defer gpa.free(best_step);
    @memset(best_step, 0);
    // Each network's parameters at its best check.
    const best_params = try gpa.alloc(f32, pop * pc);
    defer gpa.free(best_params);
    try t.setEvalData(sp.held_x, sp.held_y, sp.held_rows);
    var active = pop;
    while (rep.steps < opts.steps and active > 0) {
        const chunk = @min(opts.check_every, opts.steps - rep.steps);
        const f = opts.schedule.factor(rep.steps, opts.steps);
        // A stopped network learns at rate 0: its parameters stay exactly
        // where they are while the others go on.
        for (scaled, base, misses) |*o, r, ms| o.* = if (ms < opts.patience) r * f else 0;
        try t.setLr(scaled);
        try t.train(chunk, opts.batch, last);
        rep.steps += chunk;
        if (canceled(opts, rep.steps)) return error.Canceled;
        try t.evalLoss(held);
        var read = false;
        for (0..pop) |p| {
            if (misses[p] >= opts.patience) continue;
            if (held[p] < best[p]) {
                best[p] = held[p];
                misses[p] = 0;
                best_step[p] = rep.steps;
                if (opts.keep_best) {
                    if (!read) try t.readParams(params);
                    read = true;
                    @memcpy(best_params[p * pc ..][0..pc], params[p * pc ..][0..pc]);
                }
            } else {
                misses[p] += 1;
                if (misses[p] == opts.patience) active -= 1;
            }
        }
    }
    rep.stopped_early = rep.steps < opts.steps;
    rep.best_step = std.mem.max(usize, best_step);
    rep.held_loss = std.mem.min(f32, best);
    if (opts.best_steps) |o| @memcpy(o, best_step);
    if (opts.held_losses) |o| @memcpy(o, best);
    if (opts.keep_best) {
        // Each network's best parameters (moments and step as they are).
        var st = try t.snapshot(gpa);
        defer st.deinit(gpa);
        for (0..pop) |p| if (best_step[p] > 0) @memcpy(st.params[p * pc ..][0..pc], best_params[p * pc ..][0..pc]);
        try t.restore(&st);
    }
    // Leave the trainer at the rates it was made with.
    try t.setLr(base);
}

test "early stopping stops when held-back error turns up, and keep_best ends at the best point" {
    const a = std.testing.allocator;
    const zn = test_imports;
    // Few noisy rows and a big network: it over-learns quickly.
    const s: zn.Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 64, .act = .relu }, .{ .width = 64, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 60;
    var x: [rows * 4]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    for (0..rows) |i| {
        for (0..4) |k| x[i * 4 + k] = r.float(f32) * 2 - 1;
        // A simple rule plus a lot of noise.
        y[i] = x[i * 4] + (r.float(f32) - 0.5) * 2;
    }
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.01}, 1, .{ .backend = .cpu });
    defer t.deinit();
    const rep = try fit(a, &t, &x, &y, rows, .{ .steps = 20000, .batch = 16, .holdout = 0.3, .check_every = 50, .patience = 3 });
    try std.testing.expect(rep.stopped_early);
    try std.testing.expect(rep.steps < 20000);
    try std.testing.expect(rep.best_step < rep.steps);
    // Ended at the best point: the held-back loss now equals the best seen.
    const sp = data.split(&x, &y, 4, 1, rows, 0.3);
    const p = try a.alloc(f32, s.paramCount());
    defer a.free(p);
    try t.readParams(p);
    const held_now = try eval.loss(a, s, p, sp.held_x, sp.held_y, sp.held_rows);
    try std.testing.expectApproxEqAbs(rep.held_loss, held_now, 1e-5);
}

test "settings that would train nothing or never stop are refused" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x: [20 * 2]f32 = @splat(0.5);
    var y: [20]f32 = @splat(0.25);
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.01}, 1, .{ .backend = .cpu });
    defer t.deinit();
    const lr = [_]f32{0.01};
    // check_every 0 with a schedule and no held-back part looped forever.
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .check_every = 0, .schedule = .{ .cosine = .{} }, .lr = &lr }));
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .holdout = 0.2, .patience = 0 }));
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .batch = 0 }));
    // No step: no loss to report (it used to be whatever the buffer held).
    var last: [1]f32 = .{0};
    try t.train(0, 8, &last);
    try std.testing.expect(std.math.isNan(last[0]));
}

test "schedules: step halves on time, cosine goes from full to the floor" {
    const st: Schedule = .{ .step = .{ .every = 100, .factor = 0.5 } };
    try std.testing.expectEqual(1.0, st.factor(99, 1000));
    try std.testing.expectEqual(0.5, st.factor(100, 1000));
    try std.testing.expectEqual(0.25, st.factor(250, 1000));
    const co: Schedule = .{ .cosine = .{ .min_frac = 0.1 } };
    try std.testing.expectApproxEqAbs(1.0, co.factor(0, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(0.55, co.factor(500, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(0.1, co.factor(1000, 1000), 1e-6);
}

test "fit applies the schedule to the trainer's rates" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 6, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y = [_]f32{ 0, 1, 1, 0 };
    const base = [_]f32{ 0.04, 0.02 };
    var t: Trainer = try .init(a, std.testing.io, s, &base, 3, .{ .backend = .cpu });
    defer t.deinit();
    // Last chunk starts at step 900 of 1000: cosine there is 0.0245 of full.
    _ = try fit(a, &t, &x, &y, 4, .{ .steps = 1000, .batch = 4, .check_every = 100, .schedule = .{ .cosine = .{} }, .lr = &base });
    const f = (Schedule{ .cosine = .{} }).factor(900, 1000);
    try std.testing.expectApproxEqAbs(0.04 * f, t.cpu.lr[0], 1e-7);
    try std.testing.expectApproxEqAbs(0.02 * f, t.cpu.lr[1], 1e-7);
    // A schedule without the starting rates is refused.
    try std.testing.expectError(error.ScheduleNeedsLr, fit(a, &t, &x, &y, 4, .{ .steps = 10, .schedule = .{ .cosine = .{} } }));
}

test "without a holdout, fit trains every step" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y = [_]f32{ 0, 1, 1, 0 };
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.02}, 3, .{ .backend = .cpu });
    defer t.deinit();
    const rep = try fit(a, &t, &x, &y, 4, .{ .steps = 300, .batch = 4 });
    try std.testing.expectEqual(300, rep.steps);
    try std.testing.expect(!rep.stopped_early);
}

test "independent: each network of a population ends exactly where it would alone (CPU and card)" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const vulkan = @import("vulkan.zig");
    // Few noisy rows: networks over-learn and stop at different checks.
    const s: zn.Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 32, .act = .relu }, .{ .width = 32, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 80;
    var x0: [rows * 4]f32 = undefined;
    var y0: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(9);
    const r = prng.random();
    for (0..rows) |i| {
        for (0..4) |k| x0[i * 4 + k] = r.float(f32) * 2 - 1;
        y0[i] = x0[i * 4] * x0[i * 4 + 1] + (r.float(f32) - 0.5);
    }
    const lrs = [_]f32{ 0.03, 0.01, 0.002 };
    const pc = s.paramCount();
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    // keep_best off too: then a stopped network must stay where it stopped
    // (frozen) while the others go on; with it on, the end restores each
    // network's best and would hide a missing freeze.
    for ([_]zn.trainer.Backend{ .cpu, .vk }) |be| for ([_]bool{ true, false }) |keep| {
        if (be == .vk and dev == null) continue;
        const opts: Options = .{ .steps = 6000, .batch = 16, .holdout = 0.25, .check_every = 40, .patience = 4, .seed = 3, .independent = true, .lr = &lrs, .keep_best = keep };
        var x = x0;
        var y = y0;
        var all: Trainer = try .init(a, std.testing.io, s, &lrs, 20, .{ .backend = be, .device = dev });
        defer all.deinit();
        var steps: [3]usize = undefined;
        var held: [3]f32 = undefined;
        var o = opts;
        o.best_steps = &steps;
        o.held_losses = &held;
        const rep = try fit(a, &all, &x, &y, rows, o);
        const got = try a.alloc(f32, 3 * pc);
        defer a.free(got);
        try all.readParams(got);
        // They stopped at different points, all before the cap.
        try std.testing.expect(rep.stopped_early);
        try std.testing.expect(steps[0] != steps[2]);
        for (lrs, 0..) |lr, p| {
            var xa = x0;
            var ya = y0;
            var one: Trainer = try .init(a, std.testing.io, s, &.{lr}, 20 + p, .{ .backend = be, .device = dev });
            defer one.deinit();
            var oo = opts;
            oo.independent = false;
            oo.lr = null;
            const r1 = try fit(a, &one, &xa, &ya, rows, oo);
            const want = try a.alloc(f32, pc);
            defer a.free(want);
            try one.readParams(want);
            try std.testing.expectEqual(r1.best_step, steps[p]);
            try std.testing.expectEqual(r1.held_loss, held[p]);
            try std.testing.expectEqualSlices(f32, want, got[p * pc ..][0..pc]);
        }
    };
}

test "evalLoss equals eval.loss: CPU at 1, 3 and 16 threads and the card, walls and blocks" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const vulkan = @import("vulkan.zig");
    const cpu = @import("cpu.zig");
    const g: zn.spec.Grid = .{ .h = 5, .w = 6, .c = 2 };
    const specs = [_]zn.Spec{
        .{ .inputs = 7, .layers = &.{ .{ .width = 19, .act = .tanh }, .{ .width = 3, .act = .identity } }, .loss = .mse },
        .{ .inputs = g.size(), .grid = g, .layers = &.{ .convOn(g, 4, 3, .relu), .convOn(g, 2, 1, .identity) }, .loss = .mse },
    };
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    const rows = 101;
    for (specs) |s| {
        const x = try a.alloc(f32, rows * s.inputs);
        defer a.free(x);
        const y = try a.alloc(f32, rows * s.outputs());
        defer a.free(y);
        var prng: std.Random.DefaultPrng = .init(5);
        for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
        for (y) |*v| v.* = prng.random().float(f32);
        const all_lrs = [_]f32{ 0.01, 0.02, 0.03, 0.015, 0.025, 0.005, 0.012, 0.018 };
        // 3, 4 and 8 networks (4 and up once broke on the CPU).
        for ([_]usize{ 3, 4, 8 }) |np| for ([_]u32{ 0, 1, 3, 16 }) |threads| {
            const lrs = all_lrs[0..np];
            const be: zn.trainer.Backend = if (threads == 0) .vk else .cpu;
            if (be == .vk and dev == null) continue;
            const pool: ?*cpu.Pool = if (threads > 1) try cpu.Pool.init(a, threads) else null;
            defer if (pool) |pl| pl.deinit();
            var t: Trainer = try .init(a, std.testing.io, s, lrs, 4, .{ .backend = be, .device = dev, .pool = pool });
            defer t.deinit();
            try t.setData(x, y, rows);
            var l: [8]f32 = undefined;
            // A batch that does not divide the rows (the card's last chunk wraps).
            try t.train(2, 17, l[0..np]);
            // Card: chunks of 13 rows, so the last one wraps past the end
            // (the default batch would take all 101 rows at once; the fit
            // tests run that).
            if (be == .vk) t.vk.eval_batch_max = 13;
            try t.setEvalData(x, y, rows);
            var got: [8]f32 = undefined;
            try t.evalLoss(got[0..np]);
            const params = try a.alloc(f32, np * s.paramCount());
            defer a.free(params);
            try t.readParams(params);
            for (0..np) |p| {
                const want = try eval.loss(a, s, params[p * s.paramCount() ..][0..s.paramCount()], x, y, rows);
                try std.testing.expectApproxEqRel(want, got[p], 1e-5);
            }
        };
    }
}
