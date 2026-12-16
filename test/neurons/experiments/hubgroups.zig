// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/experiments/hubgroups.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const membersOf = @import("experiments").hubgroups.membersOf;
const freeMembers = @import("experiments").hubgroups.freeMembers;
const max_cells = @import("experiments").hubgroups.max_cells;
const Mode = @import("experiments").hubgroups.Mode;
const boards = @import("experiments").hubgroups.boards;

test "boards: own answer never shown, held-out answers never shown, padding zero" {
    const a = std.testing.allocator;
    // Five rows, w = 2; groups {0, 1, 2}, {3}, {4}; rows 2 and 4 held out.
    const g = [_]i32{ 0, 0, 0, -1, 1 };
    const members = try membersOf(a, &g);
    defer freeMembers(a, members);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, members[0]);
    try std.testing.expectEqual(@as(usize, 0), members[3].len);
    const x = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5 };
    const survived = [_]bool{ true, false, true, false, true };
    const known = [_]bool{ true, true, false, true, false };
    const c = 2 + 3;
    var b: [5 * max_cells * c]f32 = undefined;
    boards(&x, 2, members, &survived, &known, .fates, &.{ 0, 1, 2, 3, 4 }, &b);
    for (0..5) |r| {
        const board = b[r * max_cells * c ..][0 .. max_cells * c];
        // Cell 0: the row itself, present, no answer.
        try std.testing.expectEqualSlices(f32, &.{ x[2 * r], x[2 * r + 1], 1, 0, 0 }, board[0..c]);
        for (1..max_cells) |cell| {
            const cl = board[cell * c ..][0..c];
            if (cell - 1 < members[r].len) {
                const m = members[r][cell - 1];
                try std.testing.expectEqual(@as(f32, 1), cl[2]);
                // A held-out member's answer is never shown.
                if (!known[m]) try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, cl[3..5]);
                if (known[m]) try std.testing.expectEqual(@as(f32, 1), cl[if (survived[m]) 3 else 4]);
            } else for (cl) |v| try std.testing.expectEqual(@as(f32, 0), v);
        }
    }
    // Row 0's board shows row 1 died, and row 2 (held out) without an answer.
    try std.testing.expectEqualSlices(f32, &.{ 2, 2, 1, 0, 1 }, b[1 * c ..][0..c]);
    try std.testing.expectEqualSlices(f32, &.{ 3, 3, 1, 0, 0 }, b[2 * c ..][0..c]);
    // Mode `features`: no answers anywhere.
    boards(&x, 2, members, &survived, &known, .features, &.{ 0, 1, 2, 3, 4 }, &b);
    for (0..5 * max_cells) |cell| try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, b[cell * c + 3 ..][0..2]);
}
