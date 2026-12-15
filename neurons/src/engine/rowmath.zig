// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The per-row math every CPU path shares: the reference (the oracle), the
//! fast CPU trainer and scoring (eval.zig). Two places keep their own
//! copies, for speed (measured): the fast trainer's training forward
//! (cpu.zig) and conv layers' dot and axpy (conv.zig). One copy of each
//! formula, generic over the float type (the gradient check runs in f64).
//!
//! The reference and the fast trainer differ only in how a dense neuron
//! sums: `.sequential` adds bias, then each weight times input in order
//! (the reference: every sum in the obvious order); `.vector` adds the bias
//! to a vector dot product (four running sums, fused multiply-add).

const std = @import("std");
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const simd = @import("simd.zig");
const conv = @import("conv.zig");

pub const Sum = enum { sequential, vector };

pub fn Ops(comptime T: type) type {
    return struct {
        const n = simd.width(T);
        const V = @Vector(n, T);

        inline fn load(s: []const T, i: usize) V {
            return s[i..][0..n].*;
        }

        /// sum a[i] * b[i]: four running vector sums. Inline, as were the
        /// fast trainer's own copies: called, the trainer ran 4-9% slower
        /// on small nets (2026-11-29).
        pub inline fn dot(a: []const T, b: []const T) T {
            std.debug.assert(a.len == b.len);
            var acc: [4]V = @splat(@as(V, @splat(0)));
            var i: usize = 0;
            while (i + 4 * n <= a.len) : (i += 4 * n) {
                inline for (0..4) |q| acc[q] = simd.mulAdd(V, load(a, i + q * n), load(b, i + q * n), acc[q]);
            }
            while (i + n <= a.len) : (i += n) acc[0] = simd.mulAdd(V, load(a, i), load(b, i), acc[0]);
            var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
            while (i < a.len) : (i += 1) s += a[i] * b[i];
            return s;
        }

        /// y += s * x
        pub inline fn axpy(y: []T, s: T, x: []const T) void {
            std.debug.assert(x.len == y.len);
            const sv: V = @splat(s);
            var i: usize = 0;
            while (i + n <= x.len) : (i += n) y[i..][0..n].* = simd.mulAdd(V, sv, load(x, i), load(y, i));
            while (i < x.len) : (i += 1) y[i] += s * x[i];
        }

        pub fn act(a: spec_mod.Activation, z: T) T {
            return switch (a) {
                .identity => z,
                .relu => @max(z, 0),
                .tanh => std.math.tanh(z),
                .leaky_relu => if (z > 0) z else spec_mod.leaky_slope * z,
                .sigmoid => 1 / (1 + @exp(-z)),
                // Stable form: max(z, 0) + log(1 + e^-|z|).
                .softplus => @max(z, 0) + @log(1 + @exp(-@abs(z))),
                .elu => if (z > 0) z else @exp(z) - 1,
            };
        }

        /// Derivative of the activation, written in terms of its output.
        pub fn actGrad(a: spec_mod.Activation, out: T) T {
            return switch (a) {
                .identity => 1,
                .relu => if (out > 0) 1 else 0,
                .tanh => 1 - out * out,
                .leaky_relu => if (out > 0) 1 else spec_mod.leaky_slope,
                .sigmoid => out * (1 - out),
                // d/dz log(1 + e^z) = sigmoid(z) = 1 - e^-softplus(z).
                .softplus => 1 - @exp(-out),
                // Below zero out = e^z - 1, so the slope e^z = out + 1.
                .elu => if (out > 0) 1 else out + 1,
            };
        }

        pub fn logSumExp(z: []const T) T {
            var m = z[0];
            for (z) |v| m = @max(m, v);
            var s: T = 0;
            for (z) |v| s += @exp(v - m);
            return m + @log(s);
        }

        /// One row through the network: every layer's output back to back
        /// in `acts` (`s.totalWidth()`; the last `s.outputs()` are the
        /// prediction). Hidden outputs dropped by `drop` (batch row `row`)
        /// and the kept ones scaled, stored scaled.
        pub inline fn forwardRow(comptime sum: Sum, s: Spec, params: []const T, x: []const T, acts: []T, drop: spec_mod.Drop, row: u32) void {
            const scale: T = drop.scale;
            var in = x;
            var at: usize = 0;
            for (s.layers, 0..) |layer, l| {
                const n_in = s.fanIn(l);
                const w = params[s.weightOffset(l)..];
                const b = params[s.biasOffset(l)..];
                const out = acts[at..][0..layer.width];
                if (layer.conv) |cv| {
                    conv.forward(T, s.gridIn(l), cv, w, b, in, out);
                    for (out) |*o| o.* = act(layer.act, o.*);
                } else for (out, 0..) |*o, k| {
                    const wk = w[k * n_in ..][0..n_in];
                    const z = switch (sum) {
                        .sequential => blk: {
                            var z: T = b[k];
                            for (wk, in) |wi, xi| z += wi * xi;
                            break :blk z;
                        },
                        .vector => b[k] + dot(wk, in),
                    };
                    o.* = act(layer.act, z);
                }
                // No mask: every output kept at scale 1, so nothing to do.
                if (drop.threshold != 0 and l + 1 < s.layers.len) for (out, 0..) |*o, k| {
                    o.* = if (drop.keep(row, @intCast(at + k))) o.* * scale else 0;
                };
                in = out;
                at += layer.width;
            }
        }

        /// The loss of one row from its outputs (the last layer's
        /// activations): half the squared error, or the softmax groups'
        /// cross-entropy.
        pub fn rowLoss(s: Spec, out: []const T, y: []const T) T {
            switch (s.loss) {
                .mse => {
                    var l: T = 0;
                    for (out, y) |a, t| l += 0.5 * (a - t) * (a - t);
                    return l;
                },
                .softmax_groups => |groups| {
                    var l: T = 0;
                    for (groups) |g| {
                        const z = out[g.start..][0..g.len];
                        const lse = logSumExp(z);
                        for (z, y[g.start..][0..g.len]) |zi, t| l -= t * (zi - lse);
                    }
                    return l;
                },
            }
        }

        /// The output layer's deltas (dLoss/dz) for one row into `d_out`;
        /// returns the row's loss, the same value as `rowLoss` (the same
        /// terms in the same order; softmax from one log-sum-exp per group).
        pub fn outputDelta(s: Spec, out: []const T, y: []const T, d_out: []T) T {
            var l: T = 0;
            switch (s.loss) {
                .mse => {
                    const a_last = s.layers[s.layers.len - 1].act;
                    for (d_out, out, y) |*d, a, t| {
                        l += 0.5 * (a - t) * (a - t);
                        d.* = (a - t) * actGrad(a_last, a);
                    }
                },
                .softmax_groups => |groups| {
                    // Outputs in no group get no gradient.
                    @memset(d_out, 0);
                    for (groups) |g| {
                        const z = out[g.start..][0..g.len];
                        const ys = y[g.start..][0..g.len];
                        const lse = logSumExp(z);
                        var ysum: T = 0;
                        for (z, ys) |zi, t| {
                            l -= t * (zi - lse);
                            ysum += t;
                        }
                        for (d_out[g.start..][0..g.len], z, ys) |*d, zi, t| d.* = @exp(zi - lse) * ysum - t;
                    }
                },
            }
            return l;
        }
    };
}

test "dot and axpy match plain loops on every tail length" {
    inline for (.{ f32, f64 }) |T| {
        const O = Ops(T);
        var a: [70]T = undefined;
        var b: [70]T = undefined;
        for (&a, &b, 0..) |*x, *y, i| {
            x.* = @floatFromInt(i % 7);
            y.* = @as(T, @floatFromInt(i % 5)) - 2;
        }
        for (0..a.len + 1) |len| {
            var want: T = 0;
            for (a[0..len], b[0..len]) |x, y| want += x * y;
            // Small integers: exact in any order.
            try std.testing.expectEqual(want, O.dot(a[0..len], b[0..len]));
            var y1 = b;
            var y2 = b;
            O.axpy(y1[0..len], 3, a[0..len]);
            for (y2[0..len], a[0..len]) |*y, x| y.* += 3 * x;
            try std.testing.expectEqualSlices(T, &y2, &y1);
        }
    }
}

test "outputDelta's loss is rowLoss exactly, both losses" {
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 3 }, .{ .start = 4, .len = 2 } };
    const specs = [_]Spec{
        .{ .inputs = 1, .layers = &.{.{ .width = 6, .act = .identity }}, .loss = .mse },
        .{ .inputs = 1, .layers = &.{.{ .width = 6, .act = .identity }}, .loss = .{ .softmax_groups = &groups } },
    };
    const out = [_]f32{ 0.3, -1.2, 2.5, 0.7, -0.4, 0.9 };
    const y = [_]f32{ 0, 1, 0, 0.5, 0.25, 0.75 };
    for (specs) |s| {
        var d: [6]f32 = undefined;
        try std.testing.expectEqual(Ops(f32).rowLoss(s, &out, &y), Ops(f32).outputDelta(s, &out, &y, &d));
    }
}
