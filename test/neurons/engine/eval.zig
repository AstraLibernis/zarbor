// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/eval.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const cpu = @import("zneuro").cpu;
const loss = @import("zneuro").eval.loss;
const best = @import("zneuro").eval.best;
const softmaxGroups = @import("zneuro").eval.softmaxGroups;
const predictMean = @import("zneuro").eval.predictMean;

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

test "the evaluated loss equals the training loss on the same rows" {
    const a = std.testing.allocator;
    const reference = @import("zneuro").reference;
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
