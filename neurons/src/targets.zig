// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Training targets from sequences: when examples come in episodes (steps
//! of a game, a run, a trajectory), what should each step learn? The
//! episode's final result (Monte Carlo), the model's own value of the next
//! step (one-step temporal difference), or a blend (the lambda-return).
//!
//! Measured in zweave: in 9-move games the final result won (every lambda
//! below 1 scored lower); TD is for long episodes where the final result is
//! a noisy target. Both are one call here, so the choice is a number:
//! `lambda`.

const std = @import("std");

pub const Episodes = struct {
    /// Each step's final result, from that step's own point of view.
    final: []const f32,
    /// The model's value of the step after each step (ignored for an
    /// episode's last step), from the next step's own point of view.
    next_value: []const f32,
    /// Steps per episode; episodes are consecutive.
    lens: []const u32,
    /// Two players taking turns: the next step belongs to the opponent, so
    /// its value and target count negated. False: one agent throughout.
    alternating: bool,
};

/// The lambda-return per step into `out` (same length as `final`). An
/// episode's last step gets its final result; every earlier step gets
/// (1 - lambda) of the next step's value plus lambda of the next step's
/// target. lambda 1: the final result everywhere; 0: one-step TD.
pub fn lambdaReturn(e: Episodes, lambda: f32, out: []f32) void {
    std.debug.assert(e.final.len == out.len and e.next_value.len == out.len);
    std.debug.assert(lambda >= 0 and lambda <= 1);
    const sign: f32 = if (e.alternating) -1 else 1;
    var at: usize = 0;
    for (e.lens) |len| {
        var i: usize = len;
        var next: f32 = 0;
        while (i > 0) {
            i -= 1;
            const row = at + i;
            out[row] = if (i + 1 == len) e.final[row] else sign * ((1 - lambda) * e.next_value[row] + lambda * next);
            next = out[row];
        }
        at += len;
    }
    std.debug.assert(at == out.len);
}

test "lambda 1 gives the final result; lambda 0 the next value; turns flip signs" {
    // One alternating episode of 3 steps, the first player won.
    const final = [_]f32{ 1, -1, 1 };
    const next = [_]f32{ 0.4, -0.2, 0 };
    const e: Episodes = .{ .final = &final, .next_value = &next, .lens = &.{3}, .alternating = true };
    var out: [3]f32 = undefined;
    lambdaReturn(e, 1, &out);
    try std.testing.expectEqualSlices(f32, &final, &out);
    lambdaReturn(e, 0, &out);
    try std.testing.expectEqualSlices(f32, &.{ -0.4, 0.2, 1 }, &out);
    lambdaReturn(e, 0.5, &out);
    // Step 1: 0.5 * -(-0.2) + 0.5 * -(1) = -0.4; step 0: 0.5 * -0.4 + 0.5 * -(-0.4) = 0.
    try std.testing.expectApproxEqAbs(-0.4, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, out[0], 1e-6);
}

test "one agent: values carry over without a sign change; episodes stay apart" {
    const final = [_]f32{ 5, 5, 2 };
    const next = [_]f32{ 3, 0, 0 };
    const e: Episodes = .{ .final = &final, .next_value = &next, .lens = &.{ 2, 1 }, .alternating = false };
    var out: [3]f32 = undefined;
    lambdaReturn(e, 0, &out);
    try std.testing.expectEqualSlices(f32, &.{ 3, 5, 2 }, &out);
}
