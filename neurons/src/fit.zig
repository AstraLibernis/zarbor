// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One way to train, whatever the data: shuffle, hold a part back, train in
//! chunks, check the held-back error after each chunk, stop when it has not
//! improved for `patience` checks, and (optionally) end at the best checked
//! point. Only the data and the targets change between problems.
//!
//! Measured in zweave (docs/PLAN.md, "What users taught it"): three times
//! the training per round over-learned and fell from 77% to 65% of moves
//! right on a solved game; the same budget with this early stopping reached
//! 82-84% and finished fastest.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Trainer = @import("trainer.zig").Trainer;
const data = @import("data.zig");
const eval = @import("eval.zig");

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
    /// plateaus (docs/PLAN.md: L4 moved 3 to 20; the gradients sweep found
    /// 50 best or equal on all 8 challenges, for 1.6x the time).
    patience: u8 = 50,
    /// End at the best checked point (restores the trainer's state there),
    /// not at the last.
    keep_best: bool = true,
    /// How the learning rate changes over the run (applied every
    /// `check_every` steps). Needs `lr`.
    schedule: Schedule = .constant,
    /// The learning rates the trainer was made with, one per network: the
    /// schedule scales these. Required unless the schedule is constant.
    lr: ?[]const f32 = null,
};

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
    const scaled = try gpa.alloc(f32, pop);
    defer gpa.free(scaled);
    if (!watching and !scheduled) {
        try t.train(opts.steps, opts.batch, last);
        rep.steps = opts.steps;
        rep.best_step = opts.steps;
    } else {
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
            if (!watching) {
                rep.best_step = rep.steps;
                continue;
            }
            try t.readParams(params);
            const held = (try eval.best(gpa, s, params, sp.held_x, sp.held_y, sp.held_rows)).loss;
            if (held < best) {
                best = held;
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
    try t.readParams(params);
    rep.train_loss = try eval.loss(gpa, s, params[0..s.paramCount()], sp.train_x, sp.train_y, sp.train_rows);
    return rep;
}

test "early stopping stops when held-back error turns up, and keep_best ends at the best point" {
    const a = std.testing.allocator;
    const zn = @import("root.zig");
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
    const zn = @import("root.zig");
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
    const zn = @import("root.zig");
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y = [_]f32{ 0, 1, 1, 0 };
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.02}, 3, .{ .backend = .cpu });
    defer t.deinit();
    const rep = try fit(a, &t, &x, &y, 4, .{ .steps = 300, .batch = 4 });
    try std.testing.expectEqual(300, rep.steps);
    try std.testing.expect(!rep.stopped_early);
}
