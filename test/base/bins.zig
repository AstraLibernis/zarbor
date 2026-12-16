// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of the base module `bins` (src/base/bins.zig), reached by name (W3).

const std = @import("std");
const bins = @import("bins");
const equalShareCuts = bins.equalShareCuts;

test "equalShareCuts: shares, ties kept together, a spike at the smallest value" {
    const gpa = std.testing.allocator;
    var cuts: std.ArrayList(f32) = .empty;
    defer cuts.deinit(gpa);

    // Ten distinct values in five bins: a cut at every second value.
    try equalShareCuts(gpa, &cuts, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, 5);
    try std.testing.expectEqualSlices(f32, &.{ 3, 5, 7, 9 }, cuts.items);

    // Mostly the smallest value: no cut at it (the first bin would be empty), one above it.
    cuts.clearRetainingCapacity();
    try equalShareCuts(gpa, &cuts, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 5, 9 }, 5);
    try std.testing.expectEqualSlices(f32, &.{5}, cuts.items);
    // In 4 bins every share lands on the zeros: no cut at all.
    cuts.clearRetainingCapacity();
    try equalShareCuts(gpa, &cuts, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 5, 9 }, 4);
    try std.testing.expectEqual(@as(usize, 0), cuts.items.len);

    // A tie across a share boundary makes one cut, not two.
    cuts.clearRetainingCapacity();
    try equalShareCuts(gpa, &cuts, &.{ 1, 2, 2, 2, 2, 2, 3, 4 }, 4);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3 }, cuts.items);

    // One bin, or no values: no cuts.
    cuts.clearRetainingCapacity();
    try equalShareCuts(gpa, &cuts, &.{ 1, 2, 3 }, 1);
    try equalShareCuts(gpa, &cuts, &.{}, 4);
    try std.testing.expectEqual(@as(usize, 0), cuts.items.len);
}
