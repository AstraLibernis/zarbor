// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/experiments/history.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const signTest = @import("experiments").history.signTest;
const median = @import("experiments").history.median;
const upgrade = @import("experiments").history.upgrade;

test "sign test: an even split is 1, a one-sided 10-0 is 2/1024" {
    try std.testing.expectEqual(1, signTest(5, 5));
    try std.testing.expectApproxEqRel(2.0 / 1024.0, signTest(10, 0), 1e-12);
    try std.testing.expectApproxEqRel(signTest(0, 10), signTest(10, 0), 1e-12);
    // 8 against 2: P(X <= 2) = (1 + 10 + 45) / 1024, twice.
    try std.testing.expectApproxEqRel(112.0 / 1024.0, signTest(8, 2), 1e-12);
}

test "median: odd, even, NaN left out, empty" {
    var a = [_]f64{ 3, 1, 2 };
    try std.testing.expectEqual(2, median(&a));
    var b = [_]f64{ 4, 1, 3, 2 };
    try std.testing.expectEqual(2.5, median(&b));
    var c = [_]f64{ std.math.nan(f64), 5, 1 };
    try std.testing.expectEqual(3, median(&c));
    var d = [_]f64{std.math.nan(f64)};
    try std.testing.expect(std.math.isNan(median(&d)));
}

test "upgrade: old rows padded under the new header; other text untouched" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try upgrade(arena.allocator(), "a\tb\n1\t2\n3\t4\n", "a\tb\n", "a\tb\tc\n", "\tnan");
    try std.testing.expectEqualStrings("a\tb\tc\n1\t2\tnan\n3\t4\tnan\n", got);
    try std.testing.expectEqualStrings("a\tb\tc\nx\n", try upgrade(arena.allocator(), "a\tb\tc\nx\n", "a\tb\n", "a\tb\tc\n", "\tnan"));
}
