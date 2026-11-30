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

// ---- tests ----------------------------------------------------------------------

fn gradCheck(s: Spec, seed: u64) !void {
    return gradCheckDrop(s, seed, .{});
}

/// A fixed mask makes the dropped network an ordinary function of its
/// parameters, so finite differences check its gradient too.
fn gradCheckDrop(s: Spec, seed: u64, drop: spec_mod.Drop) !void {
    const M64 = Math(f64);
    const a = std.testing.allocator;
    const pc = s.paramCount();
    const p32 = try a.alloc(f32, pc);
    defer a.free(p32);
    spec_mod.initParams(s, seed, p32);
    const params = try a.alloc(f64, pc);
    defer a.free(params);
    for (params, p32) |*d, f| d.* = f;
    // Biases away from zero so ReLU kinks are not hit by the probe.
    for (0..s.layers.len) |l| for (params[s.biasOffset(l)..][0..s.biasCount(l)]) |*b| {
        b.* = 0.1;
    };

    const rows = 5;
    const n_out = s.outputs();
    var prng: std.Random.DefaultPrng = .init(seed ^ 0x5eed);
    const x = try a.alloc(f64, rows * s.inputs);
    defer a.free(x);
    const y = try a.alloc(f64, rows * n_out);
    defer a.free(y);
    for (x) |*v| v.* = prng.random().float(f64) * 2 - 1;
    for (y) |*v| v.* = prng.random().float(f64);

    const grad = try a.alloc(f64, pc);
    defer a.free(grad);
    @memset(grad, 0);
    const scratch = try a.alloc(f64, 2 * s.totalWidth());
    defer a.free(scratch);
    const dummy = try a.alloc(f64, pc);
    defer a.free(dummy);
    _ = M64.lossGradDrop(s, params, x, y, rows, grad, scratch, drop);

    const h = 1e-6;
    var worst: f64 = 0;
    for (0..pc) |i| {
        const keep = params[i];
        params[i] = keep + h;
        const up = M64.lossGradDrop(s, params, x, y, rows, dummy, scratch, drop);
        params[i] = keep - h;
        const down = M64.lossGradDrop(s, params, x, y, rows, dummy, scratch, drop);
        params[i] = keep;
        const numeric = (up - down) / (2 * h);
        const err = @abs(numeric - grad[i]) / @max(1e-6, @abs(numeric) + @abs(grad[i]));
        worst = @max(worst, err);
    }
    try std.testing.expect(worst < 1e-5);
}

test "gradients match finite differences: tanh and ReLU layers, squared error" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 6, .act = .tanh }, .{ .width = 5, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse };
    try gradCheck(s, 1);
    try gradCheck(s, 2);
}

test "gradients match finite differences: leaky ReLU, sigmoid, softplus and ELU layers" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 6, .act = .leaky_relu }, .{ .width = 5, .act = .sigmoid }, .{ .width = 5, .act = .softplus }, .{ .width = 4, .act = .elu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    try gradCheck(s, 1);
    try gradCheck(s, 2);
    // Each bend as the output layer too (its slope enters the first delta).
    for ([_]spec_mod.Activation{ .leaky_relu, .sigmoid, .softplus, .elu }) |a| {
        const s2: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 5, .act = .tanh }, .{ .width = 2, .act = a } }, .loss = .mse };
        try gradCheck(s2, 3);
    }
}

test "gradients match finite differences: conv layers (3x3 and 1x1, odd grid), then dense" {
    const g: spec_mod.Grid = .{ .h = 5, .w = 4, .c = 2 };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convOn(g, 3, 3, .tanh),
        .convOn(g, 2, 1, .elu),
        .{ .width = 4, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 1);
    try gradCheck(s, 2);
    // A conv layer as the output, with a softmax per cell (the Life shape).
    const s2: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convOn(g, 4, 3, .sigmoid),
        .convOn(g, 2, 1, .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(20) } };
    try gradCheck(s2, 3);
    // Under a dropout mask too.
    try gradCheckDrop(s, 4, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    // Masked patches: a reach-2 star, then the row above.
    const s3: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .{ .width = g.h * g.w * 3, .act = .tanh, .conv = spec_mod.Patch.star.conv(3, 2) },
        .{ .width = g.h * g.w * 2, .act = .identity, .conv = spec_mod.Patch.above.conv(2, 1) },
    }, .loss = .mse };
    try s3.validate();
    try gradCheck(s3, 5);
    // Locally connected (every cell its own weights), masked, then shared.
    var local = spec_mod.Patch.plus.conv(3, 1);
    local.shared = false;
    const s4: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .{ .width = g.h * g.w * 3, .act = .tanh, .conv = local },
        .convOn(g, 2, 1, .identity),
    }, .loss = .mse };
    try s4.validate();
    // 20 cells x (the whole 3x3 window x 2 in x 3 out + 3 biases), then
    // the shared 1x1 (3 x 2 + 2); masked positions are stored as zeros.
    try std.testing.expectEqual(20 * (9 * 2 * 3 + 3) + (3 * 2 + 2), s4.paramCount());
    try gradCheck(s4, 6);
}

test "gradients match finite differences: volumes, solid windows (cube, faces, ball past 64 mask bits), flat windows on a volume" {
    const g: spec_mod.Grid = .{ .d = 3, .h = 4, .w = 3, .c = 2 };
    // A whole 3x3x3 cube, a ball reaching 2, a flat 3x3 on each layer, then a wall.
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, .{ .channels = 3, .k = 3, .kd = 3 }, .tanh),
        .convWith(g, spec_mod.Solid.ball.conv(2, 2), .elu),
        .convOn(g, 2, 3, .sigmoid),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 7);
    // A softmax per cell of the volume, through the 3D plus and a column.
    const s2: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, spec_mod.Solid.faces.conv(3, 1), .relu),
        .convWith(g, spec_mod.Solid.column.conv(2, 1), .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(36) } };
    try s2.validate();
    try gradCheck(s2, 8);
    // Under dropout; and locally connected corners.
    try gradCheckDrop(s, 9, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    var local = spec_mod.Solid.corners.conv(2, 1);
    local.shared = false;
    const s3: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, local, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse };
    try s3.validate();
    // 36 cells x (27 window x 2 in x 2 out + 2 biases), then the wall.
    try std.testing.expectEqual(36 * (27 * 2 * 2 + 2) + (72 * 2 + 2), s3.paramCount());
    try gradCheck(s3, 10);
}

test "volume specs: what is refused" {
    const g: spec_mod.Grid = .{ .d = 2, .h = 3, .w = 3, .c = 1 };
    const ok: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, .{ .channels = 1, .k = 3, .kd = 5 }, .identity)}, .loss = .mse };
    try ok.validate();
    // An even depth, a window deeper than 2·d + 1, a mask bit past the window.
    for ([_]spec_mod.Conv{
        .{ .channels = 1, .k = 3, .kd = 2 },
        .{ .channels = 1, .k = 3, .kd = 7 },
        .{ .channels = 1, .k = 3, .kd = 3, .mask = @as(spec_mod.Mask, 1) << 27 },
        // 7x7x7 = 343 positions: past what a mask can hold.
        .{ .channels = 1, .k = 7, .kd = 5, .mask = 1 },
    }) |cv| {
        const bad: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, cv, .identity)}, .loss = .mse };
        try std.testing.expectError(error.BadConv, bad.validate());
    }
    const zero: spec_mod.Grid = .{ .d = 0, .h = 3, .w = 3, .c = 1 };
    try std.testing.expectError(error.BadGrid, zero.check());
}

test "gradients match finite differences: hubs (flat and volume, stacked, softmax per cell, dropout, unshared)" {
    const g: spec_mod.Grid = .{ .d = 2, .h = 3, .w = 4, .c = 2 };
    // A hub on a cube, then a hub on a 1x1 reading 3 channels, then a wall.
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{
        .convWith(g, .{ .channels = 3, .k = 3, .kd = 3, .hub = true }, .tanh),
        .convWith(g, .{ .channels = 2, .k = 1, .hub = true }, .elu),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse };
    try s.validate();
    try gradCheck(s, 11);
    try gradCheckDrop(s, 12, spec_mod.Drop.of(.{ .dropout = 0.3 }, 7, 0, 2));
    // Flat, masked, a softmax per cell.
    const f: spec_mod.Grid = .{ .h = 4, .w = 5, .c = 1 };
    const s2: Spec = .{ .inputs = f.size(), .grid = f, .layers = &.{
        .convWith(f, .{ .channels = 3, .k = 3, .mask = spec_mod.Patch.plus.mask(1), .hub = true }, .relu),
        .convOn(f, 2, 1, .identity),
    }, .loss = .{ .softmax_groups = &cellGroups(20) } };
    try s2.validate();
    try gradCheck(s2, 13);
    // Unshared with a hub: every cell its own hub weights too.
    const s3: Spec = .{ .inputs = f.size(), .grid = f, .layers = &.{
        .convWith(f, .{ .channels = 2, .k = 3, .shared = false, .hub = true }, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse };
    try s3.validate();
    // 20 cells x (2 out x (9 + 1 hub) + 2 biases), then the wall.
    try std.testing.expectEqual(20 * (2 * 10 + 2) + (40 * 2 + 2), s3.paramCount());
    try gradCheck(s3, 14);
}

fn cellGroups(comptime cells: u32) [cells]spec_mod.Group {
    var out: [cells]spec_mod.Group = undefined;
    for (&out, 0..) |*o, i| o.* = .{ .start = @intCast(2 * i), .len = 2 };
    return out;
}

test "conv specs: layout, and what is refused" {
    const g: spec_mod.Grid = .{ .h = 3, .w = 3, .c = 1 };
    const s: Spec = .{ .inputs = 9, .grid = g, .layers = &.{ .convOn(g, 4, 3, .relu), .{ .width = 2, .act = .identity } }, .loss = .mse };
    try s.validate();
    // 3*3*1*4 weights + 4 biases, then 36*2 + 2.
    try std.testing.expectEqual(40, s.biasOffset(0) + s.biasCount(0));
    try std.testing.expectEqual(40 + 74, s.paramCount());
    const after: Spec = .{ .inputs = 9, .grid = g, .layers = &.{ .{ .width = 9, .act = .relu }, .convOn(g, 1, 3, .identity) }, .loss = .mse };
    try std.testing.expectError(error.ConvAfterDense, after.validate());
    const no_grid: Spec = .{ .inputs = 9, .layers = &.{.convOn(g, 1, 3, .identity)}, .loss = .mse };
    try std.testing.expectError(error.BadGrid, no_grid.validate());
    const even: Spec = .{ .inputs = 9, .grid = g, .layers = &.{.convOn(g, 1, 2, .identity)}, .loss = .mse };
    try std.testing.expectError(error.BadConv, even.validate());
}

test "gradients match finite differences under a dropout mask" {
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 9, .act = .tanh }, .{ .width = 8, .act = .sigmoid }, .{ .width = 7, .act = .elu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    for ([_]f32{ 0.2, 0.5 }) |rate| {
        const d = spec_mod.Drop.of(.{ .dropout = rate }, 11, 0, 3);
        try gradCheckDrop(s, 1, d);
        try gradCheckDrop(s, 2, d);
    }
}

test "dropout: the output layer is never dropped, hidden units are, and kept ones are scaled" {
    const M = Math(f64);
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 50, .act = .identity }, .{ .width = 40, .act = .identity } }, .loss = .mse };
    var params: [s.paramCount()]f64 = undefined;
    var p32: [s.paramCount()]f32 = undefined;
    spec_mod.initParams(s, 4, &p32);
    for (&params, p32) |*d, f| d.* = f;
    // Biases of 1 so no output is zero by chance.
    for (s.layers, 0..) |layer, l| @memset(params[s.biasOffset(l)..][0..layer.width], 1);
    const x = [_]f64{ 0.3, -0.2, 0.1 };
    var plain: [s.totalWidth()]f64 = undefined;
    var dropped: [s.totalWidth()]f64 = undefined;
    M.forward(s, &params, &x, &plain);
    const d = spec_mod.Drop.of(.{ .dropout = 0.5 }, 9, 0, 0);
    M.forwardDrop(s, &params, &x, &dropped, d, 0);
    var zeros: usize = 0;
    for (plain[0..50], dropped[0..50]) |a, b| {
        if (b == 0) zeros += 1 else try std.testing.expectApproxEqRel(2 * a, b, 1e-12);
    }
    try std.testing.expect(zeros > 10 and zeros < 40);
    for (dropped[50..]) |o| try std.testing.expect(o != 0);
}

test "gradients match finite differences: softmax over groups with soft targets" {
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 3 }, .{ .start = 3, .len = 4 } };
    const s: Spec = .{ .inputs = 5, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 7, .act = .identity } }, .loss = .{ .softmax_groups = &groups } };
    try gradCheck(s, 3);
}

test "a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 5, .layers = &.{ .{ .width = 9, .act = .tanh }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    var x: [30 * 5]f32 = undefined;
    var y: [30 * 2]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(4);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, s, &lrs, 7, .{});
    defer all.deinit();
    all.setData(&x, &y, 30);
    var l3: [3]f32 = undefined;
    try all.train(5, 8, &l3);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        one.setData(&x, &y, 30);
        var l1: [1]f32 = undefined;
        try one.train(5, 8, &l1);
        try std.testing.expectEqualSlices(f32, one.params, all.params[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "training lowers the loss on a learnable problem" {
    // y = sum of inputs, a linear target a small network learns quickly.
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 64;
    var x: [rows * 3]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(9);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (x[r * 3 ..][0..3]) |*v| {
            v.* = prng.random().float(f32) - 0.5;
            sum += v.*;
        }
        y[r] = sum;
    }
    var t: Trainer = try .init(a, s, &.{ 0.01, 0.0 }, 7, .{});
    defer t.deinit();
    t.setData(&x, &y, rows);
    var first: [2]f32 = undefined;
    var last: [2]f32 = undefined;
    try t.train(1, 16, &first);
    try t.train(400, 16, &last);
    try std.testing.expect(last[0] < first[0] * 0.1);
    // Network 1 has learning rate 0: its parameters never move.
    var fresh: [s.paramCount()]f32 = undefined;
    spec_mod.initParams(s, 8, &fresh);
    try std.testing.expectEqualSlices(f32, &fresh, t.params[s.paramCount()..][0..s.paramCount()]);
}
