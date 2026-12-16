// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The reference backend: plain loops, one row and one network at a time,
//! every sum in the obvious order. Slow on purpose; it is the oracle the fast
//! backends are tested against. Generic over the float type so the gradient
//! check can run in f64.
//!
//! Training semantics every backend reproduces:
//! - step s uses rows (s*B + j) mod N for j in 0..B (B = batch size);
//! - the gradient is the batch mean;
//! - Adam with bias correction, written as
//!   w -= lr * (m * c1) / (sqrt(v * c2) + eps), c1 = 1/(1-beta1^t),
//!   c2 = 1/(1-beta2^t), t counting from 1.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const conv = @import("conv.zig");
const rowmath = @import("rowmath.zig");

pub fn Math(comptime T: type) type {
    return struct {
        const O = rowmath.Ops(T);
        const actGrad = O.actGrad;

        /// One row through the network. `acts` receives every layer's output
        /// back to back (length `s.totalWidth()`); the last `s.outputs()` are
        /// the prediction.
        pub fn forward(s: Spec, params: []const T, x: []const T, acts: []T) void {
            forwardDrop(s, params, x, acts, .{}, 0);
        }

        /// Training forward of batch row `row`: hidden outputs dropped by
        /// `drop` and the kept ones scaled (stored scaled in `acts`). Every
        /// dense sum in order (rowmath `.sequential`).
        pub fn forwardDrop(s: Spec, params: []const T, x: []const T, acts: []T, drop: spec_mod.Drop, row: u32) void {
            O.forwardRow(.sequential, s, params, x, acts, drop, row);
        }

        /// Mean loss over `rows` rows of `x` (row-major, `s.inputs` wide) and
        /// `y` (`s.outputs()` wide); adds the mean gradient into `grad`.
        /// `scratch` must hold 2 * s.totalWidth() values.
        pub fn lossGrad(s: Spec, params: []const T, x: []const T, y: []const T, rows: usize, grad: []T, scratch: []T) T {
            return lossGradDrop(s, params, x, y, rows, grad, scratch, .{});
        }

        /// lossGrad with dropout: row r of `x` is batch row r of `drop`.
        pub fn lossGradDrop(s: Spec, params: []const T, x: []const T, y: []const T, rows: usize, grad: []T, scratch: []T, drop: spec_mod.Drop) T {
            const scale: T = drop.scale;
            const tw = s.totalWidth();
            const acts = scratch[0..tw];
            const delta = scratch[tw .. 2 * tw];
            const n_out = s.outputs();
            const inv: T = 1 / @as(T, @floatFromInt(rows));
            var total: T = 0;
            for (0..rows) |r| {
                const xr = x[r * s.inputs ..][0..s.inputs];
                const yr = y[r * n_out ..][0..n_out];
                forwardDrop(s, params, xr, acts, drop, @intCast(r));
                const out = acts[tw - n_out ..];
                // Output deltas (dLoss/dz of the last layer) and the loss.
                total += O.outputDelta(s, out, yr, delta[tw - n_out ..]);

                // Back through the layers.
                var l = s.layers.len;
                var at = tw - n_out;
                while (l > 0) {
                    l -= 1;
                    const width = s.layers[l].width;
                    const n_in = s.fanIn(l);
                    const d = delta[at .. at + width];
                    const in = if (l == 0) xr else acts[at - n_in .. at];
                    const gw = grad[s.weightOffset(l)..];
                    const gb = grad[s.biasOffset(l)..];
                    const w = params[s.weightOffset(l)..];
                    const d_in: ?[]T = if (l == 0) null else delta[at - n_in .. at];
                    if (s.layers[l].conv) |cv| {
                        // Weights, biases and the sums for the layer below.
                        conv.backward(T, s.gridIn(l), cv, w, in, d, inv, gw, gb, d_in);
                    } else {
                        for (d, 0..) |dk, k| {
                            for (0..n_in) |i| gw[k * n_in + i] += inv * dk * in[i];
                            gb[k] += inv * dk;
                        }
                        if (d_in) |di| for (di, 0..) |*v, i| {
                            var sum: T = 0;
                            for (d, 0..) |dk, k| sum += w[k * n_in + i] * dk;
                            v.* = sum;
                        };
                    }
                    if (l == 0) break;
                    // Delta of the layer below. It is hidden: its stored
                    // outputs carry the mask and the scale, so its slope is
                    // the activation's slope at the unscaled output, times the
                    // scale.
                    const below = s.layers[l - 1].act;
                    for (d_in.?, in, 0..) |*di, a, i| {
                        if (!drop.keep(@intCast(r), @intCast(at - n_in + i))) {
                            di.* = 0;
                            continue;
                        }
                        di.* = di.* * actGrad(below, a / scale) * scale;
                    }
                    at -= n_in;
                }
            }
            return total * inv;
        }

        /// One Adam step at time `t` (counting from 1).
        pub fn adam(params: []T, grad: []const T, m: []T, v: []T, t: u32, lr: T, cfg: spec_mod.Adam) void {
            const b1: T = cfg.beta1;
            const b2: T = cfg.beta2;
            const tf: T = @floatFromInt(t);
            const c1 = 1 / (1 - std.math.pow(T, b1, tf));
            const c2 = 1 / (1 - std.math.pow(T, b2, tf));
            const wd: T = cfg.weight_decay;
            const mo: T = cfg.momentum;
            for (params, grad, m, v) |*w, g, *mm, *vv| {
                const step = switch (cfg.method) {
                    .adam => blk: {
                        mm.* = b1 * mm.* + (1 - b1) * g;
                        vv.* = b2 * vv.* + (1 - b2) * g * g;
                        break :blk (mm.* * c1) / (@sqrt(vv.* * c2) + cfg.eps);
                    },
                    .momentum => blk: {
                        mm.* = mo * mm.* + g;
                        break :blk mm.*;
                    },
                };
                // Decoupled decay uses the weight before this step.
                w.* -= lr * (step + wd * w.*);
            }
        }
    };
}

/// A population of networks trained by the reference loops, in f32.
pub const Trainer = struct {
    gpa: Allocator,
    spec: Spec,
    pop: usize,
    /// P blocks of `spec.paramCount()`.
    params: []f32,
    m: []f32,
    v: []f32,
    grad: []f32,
    scratch: []f32,
    lr: []f32,
    adam_cfg: spec_mod.Adam,
    seed: u64,
    t: u32 = 0,
    x: []const f32 = &.{},
    y: []const f32 = &.{},
    rows: usize = 0,

    const M = Math(f32);

    /// Network p starts from `spec.initParams(seed + p)` and learns at `lr[p]`.
    pub fn init(gpa: Allocator, s: Spec, lr: []const f32, seed: u64, cfg: spec_mod.Adam) !Trainer {
        try s.validate();
        try cfg.check();
        const pc = s.paramCount();
        const pop = lr.len;
        const params = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(params);
        const m = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(m);
        const v = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(v);
        const grad = try gpa.alloc(f32, pc);
        errdefer gpa.free(grad);
        const scratch = try gpa.alloc(f32, 2 * s.totalWidth());
        errdefer gpa.free(scratch);
        const lrs = try gpa.dupe(f32, lr);
        @memset(m, 0);
        @memset(v, 0);
        for (0..pop) |p| spec_mod.initParams(s, seed + p, params[p * pc ..][0..pc]);
        return .{ .gpa = gpa, .spec = s, .pop = pop, .params = params, .m = m, .v = v, .grad = grad, .scratch = scratch, .lr = lrs, .adam_cfg = cfg, .seed = seed };
    }

    pub fn deinit(t: *Trainer) void {
        for ([_][]f32{ t.params, t.m, t.v, t.grad, t.scratch, t.lr }) |b| t.gpa.free(b);
        t.* = undefined;
    }

    /// The data the steps draw batches from. Borrowed: it must outlive the
    /// training calls.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) void {
        std.debug.assert(x.len == rows * t.spec.inputs and y.len == rows * t.spec.outputs());
        t.x = x;
        t.y = y;
        t.rows = rows;
    }

    /// Runs `steps` Adam steps on batches of `batch` rows. Returns the last
    /// step's mean batch loss per network into `last_loss` (length P).
    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) Allocator.Error!void {
        std.debug.assert(t.rows > 0 and batch > 0 and last_loss.len == t.pop);
        const s = t.spec;
        const pc = s.paramCount();
        const xb = try t.gpa.alloc(f32, batch * s.inputs);
        defer t.gpa.free(xb);
        const yb = try t.gpa.alloc(f32, batch * s.outputs());
        defer t.gpa.free(yb);
        for (0..steps) |_| {
            fillBatch(s, t.x, t.y, t.rows, t.t, batch, xb, yb);
            const step = t.t;
            t.t += 1;
            for (0..t.pop) |p| {
                @memset(t.grad, 0);
                const params = t.params[p * pc ..][0..pc];
                last_loss[p] = M.lossGradDrop(s, params, xb, yb, batch, t.grad, t.scratch, .of(t.adam_cfg, t.seed, p, step));
                M.adam(params, t.grad, t.m[p * pc ..][0..pc], t.v[p * pc ..][0..pc], t.t, t.lr[p], t.adam_cfg);
            }
        }
    }

    /// Predictions of network p for `rows` rows of `x`, into `out`.
    pub fn predict(t: *Trainer, p: usize, x: []const f32, rows: usize, out: []f32) void {
        const s = t.spec;
        const pc = s.paramCount();
        const n_out = s.outputs();
        const tw = s.totalWidth();
        for (0..rows) |r| {
            M.forward(s, t.params[p * pc ..][0..pc], x[r * s.inputs ..][0..s.inputs], t.scratch[0..tw]);
            @memcpy(out[r * n_out ..][0..n_out], t.scratch[tw - n_out .. tw]);
        }
    }
};

/// The rows of step `step`: (step*batch + j) mod rows.
pub fn fillBatch(s: Spec, x: []const f32, y: []const f32, rows: usize, step: u64, batch: usize, xb: []f32, yb: []f32) void {
    const n_out = s.outputs();
    for (0..batch) |j| {
        const r: usize = @intCast((step * batch + j) % rows);
        @memcpy(xb[j * s.inputs ..][0..s.inputs], x[r * s.inputs ..][0..s.inputs]);
        @memcpy(yb[j * n_out ..][0..n_out], y[r * n_out ..][0..n_out]);
    }
}
