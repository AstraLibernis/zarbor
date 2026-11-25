// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What a network is, independent of where it runs: a stack of dense layers
//! and a loss, plus the one parameter layout every backend shares, and the
//! one deterministic initialisation they all start from.
//!
//! Layout of one network's parameters: for each layer, its weights
//! `W[out][in]` (row-major), then its biases `b[out]`. A population of P
//! networks stores P such blocks back to back.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// The bend inside each neuron. Every backend computes the derivative from
/// the activation's output alone (it does not keep the value before the
/// bend), so only bends whose slope can be read off their output are here.
/// (GELU and SiLU cannot; they would need the pre-activation kept.)
pub const Activation = enum(u32) {
    identity,
    relu,
    tanh,
    /// z, or 0.01 z below zero (keeps a small slope where ReLU has none).
    leaky_relu,
    /// 1 / (1 + e^-z), between 0 and 1.
    sigmoid,
    /// log(1 + e^z): a smooth ReLU.
    softplus,
    /// z, or e^z - 1 below zero.
    elu,

    /// ReLU-like bends get He initialisation; the others Glorot.
    pub fn reluLike(a: Activation) bool {
        return switch (a) {
            .relu, .leaky_relu, .softplus, .elu => true,
            else => false,
        };
    }
};

/// The leaky ReLU's slope below zero.
pub const leaky_slope: f32 = 0.01;

pub const Layer = struct {
    width: u32,
    act: Activation,
};

/// A contiguous range of outputs that forms one softmax.
pub const Group = struct { start: u32, len: u32 };

pub const Loss = union(enum) {
    /// 0.5 * sum over outputs of (a - y)^2, averaged over the batch.
    mse,
    /// Softmax over each group of outputs; targets are non-negative weights
    /// (a distribution, or counts): loss = -sum y * log p, averaged over the
    /// batch. The last layer should be `identity`.
    softmax_groups: []const Group,
};

pub const Spec = struct {
    inputs: u32,
    layers: []const Layer,
    loss: Loss,

    pub fn outputs(s: Spec) u32 {
        return s.layers[s.layers.len - 1].width;
    }

    /// Width of layer `l`'s input.
    pub fn fanIn(s: Spec, l: usize) u32 {
        return if (l == 0) s.inputs else s.layers[l - 1].width;
    }

    /// Where layer `l`'s weights start in one network's parameter block; its
    /// biases follow right after them.
    pub fn weightOffset(s: Spec, l: usize) usize {
        var at: usize = 0;
        for (0..l) |k| at += @as(usize, s.fanIn(k)) * s.layers[k].width + s.layers[k].width;
        return at;
    }
    pub fn biasOffset(s: Spec, l: usize) usize {
        return s.weightOffset(l) + @as(usize, s.fanIn(l)) * s.layers[l].width;
    }

    pub fn paramCount(s: Spec) usize {
        return s.weightOffset(s.layers.len);
    }

    /// The widest layer, inputs included: the scratch one activation row needs.
    pub fn maxWidth(s: Spec) u32 {
        var m = s.inputs;
        for (s.layers) |l| m = @max(m, l.width);
        return m;
    }

    /// Sum of all layer widths: one row's activations, every layer.
    pub fn totalWidth(s: Spec) usize {
        var t: usize = 0;
        for (s.layers) |l| t += l.width;
        return t;
    }

    pub const Invalid = error{ NoLayers, ZeroWidth, BadGroup, SoftmaxNeedsIdentity };

    pub fn validate(s: Spec) Invalid!void {
        if (s.layers.len == 0) return error.NoLayers;
        if (s.inputs == 0) return error.ZeroWidth;
        for (s.layers) |l| if (l.width == 0) return error.ZeroWidth;
        switch (s.loss) {
            .mse => {},
            .softmax_groups => |groups| {
                if (s.layers[s.layers.len - 1].act != .identity) return error.SoftmaxNeedsIdentity;
                for (groups) |g| {
                    if (g.len == 0 or @as(u64, g.start) + g.len > s.outputs()) return error.BadGroup;
                }
            },
        }
    }
};

/// The update rule.
pub const Method = enum(u32) {
    /// Adam with bias correction.
    adam,
    /// Plain gradient descent with momentum: m = momentum·m + g; w -= lr·m.
    momentum,
};

/// Optimiser settings shared by every backend (named Adam for history).
pub const Adam = struct {
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    method: Method = .adam,
    /// For `.momentum`: how much of the last step carries over.
    momentum: f32 = 0.9,
    /// Decoupled weight decay (AdamW): every step also moves each
    /// parameter by -lr · weight_decay · w, pulling it toward zero.
    /// Applied to every parameter, biases included. 0: off.
    weight_decay: f32 = 0,
    /// Inverted dropout, training only: each step every hidden unit's
    /// output is zeroed with this probability and the kept ones are scaled
    /// by 1 / (1 - dropout), so predictions need no change. Never on the
    /// output layer. 0: off; must be below 1.
    dropout: f32 = 0,

    pub fn check(cfg: Adam) error{BadDropout}!void {
        if (!(cfg.dropout >= 0 and cfg.dropout < 1)) return error.BadDropout;
    }
};

/// The same settings under their general name.
pub const Optimizer = Adam;

/// One network's dropout mask for one step, the same on every backend:
/// unit `unit` (its place in a row of all layers' outputs) of batch row
/// `row` is kept when `dropHash(seed, step, row, unit) >= threshold`.
/// The shaders compute the same hash (shaders/nn_common.glsl).
pub const Drop = struct {
    /// 0 keeps every unit.
    threshold: u32 = 0,
    scale: f32 = 1,
    seed: u32 = 0,
    /// The batch number (0 for the first step).
    step: u32 = 0,

    /// Network p of a trainer made with `seed` (each network's mask seed
    /// is its parameter seed, so a population member drops exactly what it
    /// would alone).
    pub fn of(cfg: Adam, seed: u64, p: usize, step: u32) Drop {
        return .{ .threshold = dropThreshold(cfg.dropout), .scale = dropScale(cfg.dropout), .seed = @truncate(seed +% p), .step = step };
    }

    pub fn keep(d: Drop, row: u32, unit: u32) bool {
        return d.threshold == 0 or dropHash(d.seed, d.step, row, unit) >= d.threshold;
    }
};

pub fn dropThreshold(rate: f32) u32 {
    std.debug.assert(rate >= 0 and rate < 1);
    // rate < 1, so the product is below 2^32.
    return @trunc(@as(f64, rate) * 4294967296.0);
}

pub fn dropScale(rate: f32) f32 {
    return 1 / (1 - rate);
}

pub fn dropHash(seed: u32, step: u32, row: u32, unit: u32) u32 {
    return mix32(unit ^ mix32(row ^ mix32(step ^ mix32(seed))));
}

/// A 32-bit integer finaliser (lowbias32): every input bit moves every
/// output bit.
fn mix32(x0: u32) u32 {
    var x = x0;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

test "dropout masks drop about the asked share, and differ by step, row and seed" {
    const cfg: Adam = .{ .dropout = 0.3 };
    const d = Drop.of(cfg, 5, 0, 0);
    var dropped: usize = 0;
    const n = 100_000;
    for (0..n) |i| {
        if (!d.keep(@intCast(i / 100), @intCast(i % 100))) dropped += 1;
    }
    const share = @as(f64, @floatFromInt(dropped)) / n;
    try std.testing.expect(@abs(share - 0.3) < 0.01);
    var differ: [3]usize = @splat(0);
    for (0..1000) |u| {
        const unit: u32 = @intCast(u);
        if (d.keep(0, unit) != Drop.of(cfg, 5, 0, 1).keep(0, unit)) differ[0] += 1;
        if (d.keep(0, unit) != d.keep(1, unit)) differ[1] += 1;
        if (d.keep(0, unit) != Drop.of(cfg, 5, 1, 0).keep(0, unit)) differ[2] += 1;
    }
    // Independent masks at 0.3 disagree on 2 * 0.3 * 0.7 = 42% of units.
    for (differ) |c| try std.testing.expect(c > 330 and c < 510);
    // Off keeps everything; the rate must be below 1.
    try std.testing.expect(Drop.of(.{}, 5, 0, 0).keep(3, 4));
    try std.testing.expectError(error.BadDropout, (Adam{ .dropout = 1 }).check());
    try std.testing.expectError(error.BadDropout, (Adam{ .dropout = -0.1 }).check());
}

/// Fills one network's parameters: weights uniform in +-limit (He for ReLU
/// layers, Glorot otherwise), biases zero. Same seed, same numbers, on every
/// backend, because every backend calls this on the CPU.
pub fn initParams(s: Spec, seed: u64, out: []f32) void {
    std.debug.assert(out.len == s.paramCount());
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    for (s.layers, 0..) |layer, l| {
        const fan_in: f32 = @floatFromInt(s.fanIn(l));
        const fan_out: f32 = @floatFromInt(layer.width);
        const limit = if (layer.act.reluLike()) @sqrt(6.0 / fan_in) else @sqrt(6.0 / (fan_in + fan_out));
        const w = out[s.weightOffset(l)..s.biasOffset(l)];
        for (w) |*x| x.* = (r.float(f32) * 2 - 1) * limit;
        @memset(out[s.biasOffset(l) .. s.biasOffset(l) + layer.width], 0);
    }
}

test "layout offsets tile the parameter block" {
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    try s.validate();
    try std.testing.expectEqual(@as(usize, 0), s.weightOffset(0));
    try std.testing.expectEqual(@as(usize, 12), s.biasOffset(0));
    try std.testing.expectEqual(@as(usize, 16), s.weightOffset(1));
    try std.testing.expectEqual(@as(usize, 24), s.biasOffset(1));
    try std.testing.expectEqual(@as(usize, 26), s.paramCount());
}

test "invalid specs are refused" {
    try std.testing.expectError(error.NoLayers, (Spec{ .inputs = 2, .layers = &.{}, .loss = .mse }).validate());
    const groups = [_]Group{.{ .start = 1, .len = 2 }};
    const relu_last: Spec = .{ .inputs = 2, .layers = &.{.{ .width = 3, .act = .relu }}, .loss = .{ .softmax_groups = &groups } };
    try std.testing.expectError(error.SoftmaxNeedsIdentity, relu_last.validate());
    const too_far = [_]Group{.{ .start = 2, .len = 2 }};
    const bad: Spec = .{ .inputs = 2, .layers = &.{.{ .width = 3, .act = .identity }}, .loss = .{ .softmax_groups = &too_far } };
    try std.testing.expectError(error.BadGroup, bad.validate());
}

test "initialisation is deterministic and within its limits" {
    const s: Spec = .{ .inputs = 8, .layers = &.{ .{ .width = 16, .act = .relu }, .{ .width = 4, .act = .tanh } }, .loss = .mse };
    var a: [s.paramCount()]f32 = undefined;
    var b: [s.paramCount()]f32 = undefined;
    initParams(s, 42, &a);
    initParams(s, 42, &b);
    try std.testing.expectEqualSlices(f32, &a, &b);
    const lim0 = @sqrt(6.0 / 8.0);
    for (a[0..s.biasOffset(0)]) |x| try std.testing.expect(@abs(x) <= lim0);
    for (a[s.biasOffset(0)..s.weightOffset(1)]) |x| try std.testing.expectEqual(@as(f32, 0), x);
    initParams(s, 43, &b);
    try std.testing.expect(!std.mem.eql(f32, &a, &b));
}
