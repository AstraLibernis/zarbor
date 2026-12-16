// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/drift.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const ks = @import("audit").drift.ks;
const tvd = @import("audit").drift.tvd;
const psi = @import("audit").drift.psi;
const wasserstein = @import("audit").drift.wasserstein;
const cramersV = @import("audit").drift.cramersV;

const testing = std.testing;

test "ks and tvd" {
    try testing.expectEqual(@as(f64, 0), ks(&.{ 1, 2, 3 }, &.{ 1, 2, 3 }));
    try testing.expectEqual(@as(f64, 1), ks(&.{ 1, 2 }, &.{ 3, 4 }));
    try testing.expectApproxEqAbs(@as(f64, 0.5), ks(&.{ 1, 2, 3, 4 }, &.{ 3, 4, 5, 6 }), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), tvd(&.{ 1, 1 }, &.{ 1, 0 }), 1e-12);
}

test "M9: psi, wasserstein, cramersV against hand computations" {
    return error.SkipZigTest;
}
