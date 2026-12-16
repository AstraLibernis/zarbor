// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One way to train, whatever the data: shuffle, hold a part back, train in
//! chunks, check the held-back error after each chunk, stop when it has not
//! improved for `patience` checks, and (optionally) end at the best checked
//! point. Only the data and the targets change between problems.
//!
//! Measured in zweave (plans/zarbor/archive/neurons-PLAN-2026-11-30.md, "What users taught it"): three times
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
    /// plateaus (plans/zarbor/archive/neurons-PLAN-2026-11-30.md: L4 moved 3 to 20; the gradients sweep found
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
    /// gets one big step instead of many small ones (plans/zarbor/archive/neurons-PLAN-2026-11-30.md, "What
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
