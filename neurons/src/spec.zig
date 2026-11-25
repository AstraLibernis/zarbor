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
};

/// The same settings under their general name.
pub const Optimizer = Adam;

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
