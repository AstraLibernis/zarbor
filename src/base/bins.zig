// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Equal-count bins that keep tied values together, for any part (FAMILY-MAP duplicate #3).
//! One rule, used by neurons' table encoding (`fitNumber`) and by the error map's number
//! groupings (`errors.numberKeys`), which had the same loop twice. A value's bin is how many
//! cuts are at or below it.
//!
//! Not here, on purpose: audit's `target_rate.binEdges`, which re-aims each cut at an equal
//! share of the rows still unbinned (better on a spike such as 91% zeros) and so cuts
//! differently; moving every part to one rule would change outputs, which is the owner's
//! decision, not part of the merge. The trees keep their own quantiser (`bin_edges.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Appends to `cuts` (empty on entry) the value at each equal share of `sorted` (ascending, no
/// NaN): `sorted[b * n / bins]` for b in 1..bins, kept only when above the smallest value and
/// above the cut before it, so equal values never straddle a cut and a column with few values
/// gets few bins. Nothing for `bins` < 2 or no values.
pub fn equalShareCuts(gpa: Allocator, cuts: *std.ArrayList(f32), sorted: []const f32, bins: u32) Allocator.Error!void {
    std.debug.assert(cuts.items.len == 0);
    if (sorted.len == 0) return;
    for (1..bins) |b| {
        const e = sorted[b * sorted.len / bins];
        const last = if (cuts.items.len == 0) sorted[0] else cuts.items[cuts.items.len - 1];
        if (e > last) try cuts.append(gpa, e);
    }
}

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
