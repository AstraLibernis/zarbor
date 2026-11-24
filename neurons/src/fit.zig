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
    /// Stop after this many checks in a row without a new best.
    patience: u8 = 2,
    /// End at the best checked point (restores the trainer's state there),
    /// not at the last.
    keep_best: bool = true,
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
    if (opts.holdout == 0 or sp.held_rows == 0) {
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
            try t.train(chunk, opts.batch, last);
            rep.steps += chunk;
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
        rep.held_loss = best;
        if (opts.keep_best) if (best_state) |*st| try t.restore(st);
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
