// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Learning-rate sweep with populations: one network per rate, trained side
//! by side, the best kept by validation loss. When the best rate sits on an
//! edge of the grid, the optimum may lie beyond it, so the grid moves that
//! way (each rate multiplied or divided by the grid's span) and the sweep
//! runs again, up to `max_moves` times.
//!
//! Found through zweave: its recognition network picked the smallest of four
//! rates in every round (docs/archive/PLAN-2026-11-30.md, "What users taught it").

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const trainer = @import("trainer.zig");
const eval = @import("eval.zig");

pub const Options = struct {
    /// Starting rates, ascending.
    lrs: []const f32 = &.{ 3e-4, 1e-3, 3e-3, 1e-2 },
    /// How many times the grid may move past an edge.
    max_moves: usize = 2,
    steps: usize,
    batch: usize,
    seed: u64 = 1,
};

pub const Result = struct {
    /// The best network's parameters (owned by the caller's allocator).
    params: []f32,
    lr: f32,
    val_loss: f32,
    /// Grids tried (1 = the starting grid was enough).
    grids: usize,
    /// The best was still on an edge when the moves ran out.
    on_edge: bool,
};

/// Trains on (x, y), validates on (vx, vy). `backend` says where.
pub fn run(gpa: Allocator, io: std.Io, s: Spec, x: []const f32, y: []const f32, rows: usize, vx: []const f32, vy: []const f32, val_rows: usize, opts: Options, backend: trainer.Options) !Result {
    std.debug.assert(opts.lrs.len >= 2);
    const n = opts.lrs.len;
    const lrs = try gpa.dupe(f32, opts.lrs);
    defer gpa.free(lrs);
    // The factor that moves the grid by its own width.
    const span = lrs[n - 1] / lrs[0] * (lrs[1] / lrs[0]);
    const pc = s.paramCount();
    const all = try gpa.alloc(f32, n * pc);
    defer gpa.free(all);
    const loss = try gpa.alloc(f32, n);
    defer gpa.free(loss);

    var best: Result = .{ .params = try gpa.alloc(f32, pc), .lr = 0, .val_loss = std.math.inf(f32), .grids = 0, .on_edge = false };
    errdefer gpa.free(best.params);
    var moves: usize = 0;
    // Same starting point for every rate, in every grid: only the rate differs.
    var same = backend;
    same.same_start = true;
    while (true) {
        var t: trainer.Trainer = try .init(gpa, io, s, lrs, opts.seed, same);
        defer t.deinit();
        try t.setData(x, y, rows);
        try t.train(opts.steps, opts.batch, loss);
        try t.readParams(all);
        const b = try eval.best(gpa, s, all, vx, vy, val_rows);
        best.grids += 1;
        if (b.loss < best.val_loss) {
            @memcpy(best.params, all[b.index * pc ..][0..pc]);
            best.lr = lrs[b.index];
            best.val_loss = b.loss;
        }
        const edge: enum { low, high, none } = if (b.index == 0) .low else if (b.index == n - 1) .high else .none;
        // Stop when the best is inside the grid, when this grid did not beat
        // the one before (the optimum was behind us), or out of moves.
        if (edge == .none or b.loss > best.val_loss or moves == opts.max_moves) {
            best.on_edge = edge != .none and b.loss <= best.val_loss;
            return best;
        }
        for (lrs) |*lr| lr.* = if (edge == .low) lr.* / span else lr.* * span;
        moves += 1;
    }
}

test "a sweep moves past the edge toward the better rates" {
    const a = std.testing.allocator;
    // A linear target, learned in few steps: tiny rates barely move, so the
    // best of a grid of tiny rates is its top edge, and the sweep moves up.
    const s: Spec = .{ .inputs = 3, .layers = &.{.{ .width = 1, .act = .identity }}, .loss = .mse };
    var x: [64 * 3]f32 = undefined;
    var y: [64]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(4);
    for (0..64) |r| {
        var sum: f32 = 0;
        for (x[r * 3 ..][0..3]) |*v| {
            v.* = prng.random().float(f32) - 0.5;
            sum += 2 * v.*;
        }
        y[r] = sum;
    }
    const r = try run(a, std.testing.io, s, x[0 .. 48 * 3], y[0..48], 48, x[48 * 3 ..], y[48..], 16, .{
        .lrs = &.{ 1e-6, 1e-5, 1e-4 },
        .max_moves = 2,
        .steps = 200,
        .batch = 16,
    }, .{ .backend = .cpu });
    defer a.free(r.params);
    try std.testing.expect(r.grids > 1);
    try std.testing.expect(r.lr > 1e-4);
}
