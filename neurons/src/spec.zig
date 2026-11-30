// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What a network is, independent of where it runs: a stack of layers and
//! a loss, plus the one parameter layout every backend shares, and the one
//! deterministic initialisation they all start from.
//!
//! Two kinds of layer:
//! - dense (a "wall"): every unit sees every unit below.
//! - conv (a "block"): units on a d × h × w grid with `channels` per cell
//!   (unit (z, y, x, c) at ((z·h + y)·w + x)·channels + c; d = 1 is a flat
//!   board); each sees only the kd × k × k patch around its cell in the
//!   layer below, every channel of it, and every cell uses the same
//!   weights. Zero padding, stride 1, so the grid keeps its size. The
//!   inputs are a grid (`Spec.grid`) when conv layers come first; conv
//!   layers come before any dense one.
//!
//! Layout of one network's parameters: for each layer, its weights, then
//! its biases. Dense: `W[out][in]` (row-major), `b[out]`. Conv:
//! `W[c_out][kz][ky][kx][c_in]`, `b[c_out]` (with d = kd = 1 exactly the
//! flat layout `W[c_out][ky][kx][c_in]`). A population of P networks stores
//! P such blocks back to back.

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
    /// Units. For a conv layer: h · w · channels.
    width: u32,
    act: Activation,
    /// Set for a conv layer.
    conv: ?Conv = null,

    /// A conv layer on `g`'s grid: its width filled in.
    pub fn convOn(g: Grid, channels: u32, k: u32, act: Activation) Layer {
        return convWith(g, .{ .channels = channels, .k = k }, act);
    }

    /// A conv layer on `g`'s grid with any patch (a mask included).
    pub fn convWith(g: Grid, cv: Conv, act: Activation) Layer {
        return .{ .width = g.cells() * cv.channels, .act = act, .conv = cv };
    }
};

/// A patch mask: bit p for window position p (`Conv.window`). 128 bits
/// hold windows up to 11 x 11 flat or 5 x 5 x 5 solid.
pub const Mask = u128;
pub const max_mask_window = @bitSizeOf(Mask);

/// Most input channels a hub reads (its average is kept on the stack).
pub const max_hub_channels = 1024;

pub const Conv = struct {
    channels: u32,
    /// Patch side across and down, odd (1, 3, 5, 7, ...).
    k: u32 = 3,
    /// Patch depth, odd: 1 on a flat board (or to read one layer of a
    /// volume), k for a cube.
    kd: u32 = 1,
    /// Which cells of the kd x k x k window the block sees: bit
    /// p = (kz·k + ky)·k + kx (null: all of them). Weights outside the mask
    /// are kept at zero and get no gradient. See `Patch` (flat) and `Solid`
    /// (3D) for named shapes.
    mask: ?Mask = null,
    /// True: one set of weights used at every cell (a block). False:
    /// locally connected, the same window but every cell its own weights
    /// [cell][co][ky][kx][ci] and biases [cell][co] (the control that tells
    /// sharing from shape). Reference and CPU only: the card refuses it.
    shared: bool = true,
    /// A hub (docs/PLAN.md H1): every cell also reads the average of every
    /// cell of the layer below (one value per input channel), with its own
    /// weights after the window's: W[c_out][window, then hub][c_in]. News
    /// from anywhere in the grid reaches every cell. Every backend (card: D3).
    hub: bool = false,

    /// Positions in the window: kd · k · k.
    pub fn window(cv: Conv) u32 {
        return cv.kd * cv.k * cv.k;
    }

    /// Weights of one output channel reading `cin` input channels: the
    /// window's, then the hub's (one per input channel) when there is one.
    pub fn row(cv: Conv, cin: u32) u32 {
        return (cv.window() + @intFromBool(cv.hub)) * cin;
    }

    /// Whether window position p (= (kz·k + ky)·k + kx) is seen.
    pub fn seesAt(cv: Conv, p: usize) bool {
        const m = cv.mask orelse return true;
        return p < max_mask_window and (m >> @intCast(p)) & 1 == 1;
    }

    /// Flat windows (kd = 1): whether (ky, kx) is seen.
    pub fn sees(cv: Conv, ky: usize, kx: usize) bool {
        return cv.seesAt(ky * cv.k + kx);
    }

    /// Window cells seen (the effective patch size).
    pub fn seen(cv: Conv) u32 {
        return if (cv.mask) |m| @popCount(m) else cv.window();
    }
};

/// Named 3D patch shapes over a k x k x k window (k = 2·reach + 1, reach 1
/// or 2), the centre at (reach, reach, reach) and always included (the
/// cell itself). Neighbours of a cell in a cube come in three kinds:
/// sharing a face (6 at reach 1), an edge (12) or only a corner (8).
pub const Solid = enum {
    cube,
    /// Along the three axes (3D von Neumann): the 6 face neighbours at reach 1.
    faces,
    /// Two axes off by the same reach, one at zero: the 12 edge neighbours.
    edges,
    /// All three axes off: the 8 corner neighbours.
    corners,
    /// Along the axes and every diagonal (faces, edges and corners in
    /// straight lines; the whole cube at reach 1).
    star,
    /// Within Euclidean distance `reach` (faces only at reach 1).
    ball,
    /// The middle layer, whole: a flat square inside the cube.
    slab,
    /// Straight through the depth: the cells above and below only.
    column,

    pub fn mask(s: Solid, reach: u32) Mask {
        std.debug.assert(reach >= 1 and reach <= 2);
        const k = 2 * reach + 1;
        const r: i32 = @intCast(reach);
        var m: Mask = 0;
        for (0..k) |kz| for (0..k) |ky| for (0..k) |kx| {
            const dz = @as(i32, @intCast(kz)) - r;
            const dy = @as(i32, @intCast(ky)) - r;
            const dx = @as(i32, @intCast(kx)) - r;
            const az = @abs(dz);
            const ay = @abs(dy);
            const ax = @abs(dx);
            const zeros = @as(u32, @intFromBool(dz == 0)) + @intFromBool(dy == 0) + @intFromBool(dx == 0);
            // Off-axis entries all of one size: a straight line from the centre.
            const line = (az == 0 or ay == 0 or az == ay) and (az == 0 or ax == 0 or az == ax) and (ay == 0 or ax == 0 or ay == ax);
            const on = switch (s) {
                .cube => true,
                .faces => zeros >= 2,
                .edges => zeros == 3 or (zeros == 1 and line),
                .corners => zeros == 3 or (zeros == 0 and line),
                .star => line,
                .ball => dz * dz + dy * dy + dx * dx <= r * r,
                .slab => dz == 0,
                .column => dy == 0 and dx == 0,
            };
            if (on) m |= @as(Mask, 1) << @intCast((kz * k + ky) * k + kx);
        };
        return m;
    }

    pub fn conv(s: Solid, channels: u32, reach: u32) Conv {
        const k = 2 * reach + 1;
        return .{ .channels = channels, .k = k, .kd = k, .mask = if (s == .cube) null else s.mask(reach) };
    }
};

/// Named patch shapes as masks over a k x k window (k = 2·reach + 1), the
/// centre at (reach, reach). Symmetric ones, and lopsided ones for rules
/// that have a direction.
pub const Patch = enum {
    square,
    /// Up, down, left, right, out to `reach` (von Neumann for reach 1).
    plus,
    /// The diagonals out to `reach`.
    x,
    /// Every cell within city-block distance `reach`.
    diamond,
    /// plus and x together.
    star,
    /// The row above (k cells) and the cell itself.
    above,
    /// The upper half: the rows above, and the cells left of the centre.
    upper_half,

    /// The mask for this shape with the given reach (1 to 3).
    pub fn mask(p: Patch, reach: u32) u64 {
        const k = 2 * reach + 1;
        const r: i32 = @intCast(reach);
        var m: u64 = 0;
        for (0..k) |ky| for (0..k) |kx| {
            const dy = @as(i32, @intCast(ky)) - r;
            const dx = @as(i32, @intCast(kx)) - r;
            const on = switch (p) {
                .square => true,
                .plus => dy == 0 or dx == 0,
                .x => dy == dx or dy == -dx,
                .diamond => @abs(dy) + @abs(dx) <= r,
                .star => dy == 0 or dx == 0 or dy == dx or dy == -dx,
                .above => dy == -1 or (dy == 0 and dx == 0),
                .upper_half => dy < 0 or (dy == 0 and dx <= 0),
            };
            if (on) m |= @as(u64, 1) << @intCast(ky * k + kx);
        };
        return m;
    }

    pub fn conv(p: Patch, channels: u32, reach: u32) Conv {
        return .{ .channels = channels, .k = 2 * reach + 1, .mask = if (p == .square) null else p.mask(reach) };
    }
};

/// A d × h × w grid with c values per cell, cell-major:
/// ((z·h + y)·w + x)·c + channel. d = 1 (the default) is a flat board.
pub const Grid = struct {
    h: u32,
    w: u32,
    c: u32,
    /// Depth: layers of h × w boards.
    d: u32 = 1,

    pub fn cells(g: Grid) u32 {
        return g.d * g.h * g.w;
    }

    pub fn size(g: Grid) u32 {
        return g.cells() * g.c;
    }

    /// Every side and channel count nonzero and the whole grid at most
    /// `max_width` values (so `size` and the layer widths cannot overflow).
    pub fn check(g: Grid) error{BadGrid}!void {
        if (g.d == 0 or g.h == 0 or g.w == 0 or g.c == 0) return error.BadGrid;
        if (@as(u64, g.d) * g.h * g.w * g.c > max_width) return error.BadGrid;
    }
};

/// The widest layer (and input row, and grid) a spec may have: 2^24 values,
/// far past anything trained here, small enough that offsets and parameter
/// counts cannot overflow a usize.
pub const max_width: u32 = 1 << 24;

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
    /// The inputs as a grid (`inputs` = its size); needed by conv layers.
    grid: ?Grid = null,

    pub fn outputs(s: Spec) u32 {
        return s.layers[s.layers.len - 1].width;
    }

    /// Width of layer `l`'s input.
    pub fn fanIn(s: Spec, l: usize) u32 {
        return if (l == 0) s.inputs else s.layers[l - 1].width;
    }

    /// The grid a conv layer `l` reads (the inputs', or the conv layer
    /// below's).
    pub fn gridIn(s: Spec, l: usize) Grid {
        if (l == 0) return s.grid.?;
        const g = s.grid.?;
        return .{ .d = g.d, .h = g.h, .w = g.w, .c = s.layers[l - 1].conv.?.channels };
    }

    /// Weights of layer `l`.
    pub fn weightCount(s: Spec, l: usize) usize {
        const layer = s.layers[l];
        if (layer.conv) |cv| return @as(usize, cv.row(s.gridIn(l).c)) * cv.channels * s.convCopies(l);
        return @as(usize, s.fanIn(l)) * layer.width;
    }

    /// Biases of layer `l`: one per unit, or one per channel for conv
    /// (per cell when unshared).
    pub fn biasCount(s: Spec, l: usize) usize {
        const layer = s.layers[l];
        return if (layer.conv) |cv| cv.channels * s.convCopies(l) else layer.width;
    }

    /// Copies of conv layer `l`'s weights: 1 shared, one per cell unshared.
    pub fn convCopies(s: Spec, l: usize) usize {
        const cv = s.layers[l].conv.?;
        const g = s.gridIn(l);
        return if (cv.shared) 1 else g.cells();
    }

    /// Where layer `l`'s weights start in one network's parameter block; its
    /// biases follow right after them.
    pub fn weightOffset(s: Spec, l: usize) usize {
        var at: usize = 0;
        for (0..l) |k| at += s.weightCount(k) + s.biasCount(k);
        return at;
    }
    pub fn biasOffset(s: Spec, l: usize) usize {
        return s.weightOffset(l) + s.weightCount(l);
    }

    pub fn hasConv(s: Spec) bool {
        for (s.layers) |l| if (l.conv != null) return true;
        return false;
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

    pub const Invalid = error{ NoLayers, ZeroWidth, TooWide, BadGroup, SoftmaxNeedsIdentity, BadGrid, ConvAfterDense, BadConv };

    pub fn validate(s: Spec) Invalid!void {
        if (s.layers.len == 0) return error.NoLayers;
        if (s.inputs == 0) return error.ZeroWidth;
        if (s.inputs > max_width) return error.TooWide;
        for (s.layers) |l| {
            if (l.width == 0) return error.ZeroWidth;
            if (l.width > max_width) return error.TooWide;
        }
        if (s.grid) |g| {
            try g.check();
            if (g.size() != s.inputs) return error.BadGrid;
        }
        var dense_seen = false;
        for (s.layers, 0..) |l, li| {
            if (l.conv) |cv| {
                if (dense_seen) return error.ConvAfterDense;
                const g = s.grid orelse return error.BadGrid;
                if (cv.channels == 0 or cv.k % 2 == 0 or cv.k > 2 * @max(g.h, g.w) + 1) return error.BadConv;
                if (cv.kd % 2 == 0 or cv.kd > 2 * g.d + 1) return error.BadConv;
                if (cv.hub and s.gridIn(li).c > max_hub_channels) return error.BadConv;
                // Bounds the window before anything multiplies by it.
                if (@as(u64, cv.kd) * cv.k * cv.k > max_width) return error.BadConv;
                if (cv.mask) |m| {
                    // The window fits the mask's bits; no bits past it; not empty.
                    const win = cv.window();
                    if (win > max_mask_window or m == 0 or (win < max_mask_window and m >> @intCast(win) != 0)) return error.BadConv;
                }
                if (l.width != @as(u64, g.cells()) * cv.channels) return error.BadConv;
            } else dense_seen = true;
        }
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

    pub fn check(cfg: Adam) error{ BadDropout, BadOptimizer }!void {
        if (!(cfg.dropout >= 0 and cfg.dropout < 1)) return error.BadDropout;
        // Written so NaN fails every test.
        const unit = struct {
            fn f(x: f32) bool {
                return x >= 0 and x < 1;
            }
        }.f;
        if (!unit(cfg.beta1) or !unit(cfg.beta2) or !unit(cfg.momentum)) return error.BadOptimizer;
        if (!(cfg.eps > 0 and std.math.isFinite(cfg.eps))) return error.BadOptimizer;
        if (!(cfg.weight_decay >= 0 and std.math.isFinite(cfg.weight_decay))) return error.BadOptimizer;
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

test "a grid too big to multiply out is refused before anything overflows" {
    try std.testing.expectError(error.BadGrid, (Grid{ .h = 70000, .w = 70000, .c = 1 }).check());
    try std.testing.expectError(error.BadGrid, (Grid{ .h = 0, .w = 4, .c = 1 }).check());
    try (Grid{ .h = 64, .w = 64, .c = 3 }).check();
    const wide: Spec = .{ .inputs = 2, .layers = &.{ .{ .width = max_width + 1, .act = .identity } }, .loss = .mse };
    try std.testing.expectError(error.TooWide, wide.validate());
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
    try std.testing.expectError(error.BadOptimizer, (Adam{ .beta2 = 1 }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .eps = 0 }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .momentum = std.math.nan(f32) }).check());
    try std.testing.expectError(error.BadOptimizer, (Adam{ .weight_decay = -1 }).check());
}

/// Fills one network's parameters: weights uniform in +-limit (He for ReLU
/// layers, Glorot otherwise), biases zero. Same seed, same numbers, on every
/// backend, because every backend calls this on the CPU.
pub fn initParams(s: Spec, seed: u64, out: []f32) void {
    std.debug.assert(out.len == s.paramCount());
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    for (s.layers, 0..) |layer, l| {
        // What one unit sums over, and what one input feeds.
        // A hub is one more input position per channel.
        const fi: u32, const fo: u32 = if (layer.conv) |cv| .{ (cv.seen() + @intFromBool(cv.hub)) * s.gridIn(l).c, cv.seen() * cv.channels } else .{ s.fanIn(l), layer.width };
        const fan_in: f32 = @floatFromInt(fi);
        const fan_out: f32 = @floatFromInt(fo);
        const limit = if (layer.act.reluLike()) @sqrt(6.0 / fan_in) else @sqrt(6.0 / (fan_in + fan_out));
        const w = out[s.weightOffset(l)..s.biasOffset(l)];
        for (w) |*x| x.* = (r.float(f32) * 2 - 1) * limit;
        // Weights outside a conv mask start (and stay) at zero.
        if (layer.conv) |cv| if (cv.mask != null) {
            const cin = s.gridIn(l).c;
            const win = cv.window();
            const row = cv.row(cin);
            const per = cv.channels * row;
            // Every cell's copy when unshared; the hub's weights are never masked.
            for (0..s.convCopies(l)) |copy| for (0..cv.channels) |co| for (0..win) |p| {
                if (!cv.seesAt(p)) @memset(w[copy * per + co * row + p * cin ..][0..cin], 0);
            };
        };
        @memset(out[s.biasOffset(l)..][0..s.biasCount(l)], 0);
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

test "an unshared masked block: every cell's copy starts with its masked weights at zero" {
    const g: Grid = .{ .h = 3, .w = 4, .c = 2 };
    const cv: Conv = .{ .channels = 3, .k = 3, .mask = Patch.plus.mask(1), .shared = false };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convWith(g, cv, .relu)}, .loss = .mse };
    var params: [12 * (9 * 2 * 3 + 3)]f32 = undefined;
    try std.testing.expectEqual(params.len, s.paramCount());
    initParams(s, 5, &params);
    const per = 9 * 2 * 3;
    for (0..12) |copy| for (0..3) |co| for (0..3) |ky| for (0..3) |kx| for (0..2) |ci| {
        const v = params[copy * per + ((co * 3 + ky) * 3 + kx) * 2 + ci];
        if (cv.sees(ky, kx)) try std.testing.expect(v != 0) else try std.testing.expectEqual(0, v);
    };
}
