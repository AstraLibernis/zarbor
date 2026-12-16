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
