// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Using a trained network: its loss on data it did not train on, the best
//! network of a population by that loss, and outputs as probabilities.
//! Works on any backend's parameters (read them back with
//! `Trainer.readParams`), on the CPU.
//!
//! Added because zweave's recognition network needed all three; nothing here
//! is specific to zweave (docs/PLAN.md, "What users taught it").

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");

/// Mean loss of one network over `rows` rows, the same loss training
/// minimises. Caller frees nothing; `gpa` is used for scratch.
pub fn loss(gpa: Allocator, s: Spec, params: []const f32, x: []const f32, y: []const f32, rows: usize) Allocator.Error!f32 {
    const n_out = s.outputs();
    const acts = try gpa.alloc(f32, s.totalWidth());
    defer gpa.free(acts);
    const out = try gpa.alloc(f32, n_out);
    defer gpa.free(out);
    var total: f64 = 0;
    for (0..rows) |r| {
        cpu.forward(s, params, x[r * s.inputs ..][0..s.inputs], 1, out, acts);
        const t = y[r * n_out ..][0..n_out];
        switch (s.loss) {
            .mse => for (out, t) |a, b| {
                total += 0.5 * (a - b) * (a - b);
            },
            .softmax_groups => |groups| for (groups) |g| {
                const z = out[g.start..][0..g.len];
                const lse = logSumExp(z);
                for (z, t[g.start..][0..g.len]) |zi, ti| total -= ti * (zi - lse);
            },
        }
    }
    return @floatCast(total / @as(f64, @floatFromInt(@max(rows, 1))));
}

/// The network of a population (P blocks of parameters) with the lowest
/// loss on the given rows, and that loss.
pub fn best(gpa: Allocator, s: Spec, params_all: []const f32, x: []const f32, y: []const f32, rows: usize) Allocator.Error!struct { index: usize, loss: f32 } {
    const pc = s.paramCount();
    std.debug.assert(params_all.len % pc == 0 and params_all.len > 0);
    var bi: usize = 0;
    var bl: f32 = std.math.inf(f32);
    for (0..params_all.len / pc) |p| {
        const l = try loss(gpa, s, params_all[p * pc ..][0..pc], x, y, rows);
        // NaN never wins.
        if (l < bl) {
            bi = p;
            bl = l;
        }
    }
    return .{ .index = bi, .loss = bl };
}

/// Turns one row of raw outputs into probabilities, group by group (outputs
/// outside every group are left as they are). For a `softmax_groups` spec.
pub fn softmaxGroups(s: Spec, out: []f32) void {
    for (s.loss.softmax_groups) |g| {
        const z = out[g.start..][0..g.len];
        const lse = logSumExp(z);
        for (z) |*v| v.* = @exp(v.* - lse);
    }
}

/// An ensemble's answer for `rows` rows: the average over the population's
/// networks (P blocks of parameters). For a softmax spec the members'
/// probabilities are averaged, so `out` holds probabilities; otherwise the
/// raw outputs are. `out` is rows × outputs.
pub fn predictMean(gpa: Allocator, s: Spec, params_all: []const f32, x: []const f32, rows: usize, out: []f32) Allocator.Error!void {
    const pc = s.paramCount();
    std.debug.assert(params_all.len % pc == 0 and params_all.len > 0);
    const pop = params_all.len / pc;
    const n_out = s.outputs();
    std.debug.assert(out.len == rows * n_out);
    const acts = try gpa.alloc(f32, s.totalWidth());
    defer gpa.free(acts);
    const one = try gpa.alloc(f32, n_out);
    defer gpa.free(one);
    @memset(out, 0);
    const inv = 1 / @as(f32, @floatFromInt(pop));
    for (0..rows) |r| {
        const o = out[r * n_out ..][0..n_out];
        for (0..pop) |p| {
            cpu.forward(s, params_all[p * pc ..][0..pc], x[r * s.inputs ..][0..s.inputs], 1, one, acts);
            if (s.loss == .softmax_groups) softmaxGroups(s, one);
            for (o, one) |*a, b| a.* += b * inv;
        }
    }
}

test "predictMean of a population of one equals its single prediction; two average" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 3, .act = .tanh }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    const pc = s.paramCount();
    const ps = try a.alloc(f32, 2 * pc);
    defer a.free(ps);
    spec_mod.initParams(s, 1, ps[0..pc]);
    spec_mod.initParams(s, 2, ps[pc..]);
    const x = [_]f32{ 0.3, -0.7 };
    var acts: [5]f32 = undefined;
    var o1: [2]f32 = undefined;
    var o2: [2]f32 = undefined;
    cpu.forward(s, ps[0..pc], &x, 1, &o1, &acts);
    cpu.forward(s, ps[pc..], &x, 1, &o2, &acts);
    var m: [2]f32 = undefined;
    try predictMean(a, s, ps[0..pc], &x, 1, &m);
    try std.testing.expectEqualSlices(f32, &o1, &m);
    try predictMean(a, s, ps, &x, 1, &m);
    for (m, o1, o2) |v, p, q| try std.testing.expectApproxEqAbs((p + q) / 2, v, 1e-6);
}

fn logSumExp(z: []const f32) f32 {
    var m = z[0];
    for (z) |v| m = @max(m, v);
    var s: f32 = 0;
    for (z) |v| s += @exp(v - m);
    return m + @log(s);
}

test "the evaluated loss equals the training loss on the same rows" {
    const a = std.testing.allocator;
    const reference = @import("reference.zig");
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 3 }, .{ .start = 3, .len = 2 } };
    const s: Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 9, .act = .tanh }, .{ .width = 5, .act = .identity } }, .loss = .{ .softmax_groups = &groups } };
    var x: [12 * 4]f32 = undefined;
    var y: [12 * 5]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(6);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    var params: [s.paramCount()]f32 = undefined;
    spec_mod.initParams(s, 1, &params);
    var grad: [s.paramCount()]f32 = @splat(0);
    var scratch: [2 * 14]f32 = undefined;
    const want = reference.Math(f32).lossGrad(s, &params, &x, &y, 12, &grad, &scratch);
    const got = try loss(a, s, &params, &x, &y, 12);
    try std.testing.expectApproxEqRel(want, got, 1e-5);
}

test "best picks the population member with the lowest loss" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 1, .layers = &.{.{ .width = 1, .act = .identity }}, .loss = .mse };
    // y = 2x; members: w = 0, w = 2 (exact), w = 5.
    const all = [_]f32{ 0, 0, 2, 0, 5, 0 };
    const x = [_]f32{ 1, 2, 3 };
    const y = [_]f32{ 2, 4, 6 };
    const r = try best(a, s, &all, &x, &y, 3);
    try std.testing.expectEqual(@as(usize, 1), r.index);
    try std.testing.expectEqual(@as(f32, 0), r.loss);
}

test "softmax groups turn each group into probabilities" {
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 2 }, .{ .start = 2, .len = 3 } };
    const s: Spec = .{ .inputs = 1, .layers = &.{.{ .width = 5, .act = .identity }}, .loss = .{ .softmax_groups = &groups } };
    var out = [_]f32{ 0, 0, 1, 1, 1 };
    softmaxGroups(s, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), out[4], 1e-6);
}
