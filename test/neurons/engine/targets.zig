// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/targets.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Episodes = @import("zneuro").targets.Episodes;
const lambdaReturn = @import("zneuro").targets.lambdaReturn;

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
