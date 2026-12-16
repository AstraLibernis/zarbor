// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/challenges/timestack.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const depth = @import("zneuro").timestack.depth;
const rules = @import("zneuro").timestack.rules;
const needs = @import("zneuro").timestack.needs;
const step = @import("zneuro").timestack.step;
const make = @import("zneuro").timestack.make;

test "history rules: the past changes the answer only where the rule reads it" {
    // A dead centre with exactly 3 live neighbours now: born under plain Life.
    var b0: [25]f32 = @splat(0);
    var b1: [25]f32 = @splat(0);
    var b2: [25]f32 = @splat(0);
    for ([_]usize{ 6, 7, 8 }) |c| b2[c] = 1; // the row above the centre (12)
    var next: [25]bool = undefined;
    step(.current, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(next[12]);
    step(.memory, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(next[12]);
    // The centre was alive two steps ago: plain Life does not care, memory bars the birth.
    b0[12] = 1;
    step(.current, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(next[12]);
    step(.memory, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(!next[12]);
    // A neighbour's past does not matter to memory, only the cell's own.
    b0[12] = 0;
    b1[11] = 1;
    step(.memory, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(next[12]);
    // Space and time: 3 now + 1 a step ago = 4 around a dead cell: not born;
    // one more two steps ago makes 5: born.
    step(.spacetime, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(!next[12]);
    b0[13] = 1;
    step(.spacetime, 5, 5, .{ &b0, &b1, &b2 }, &next);
    try std.testing.expect(next[12]);
}

test "a history set: the same boards as depth and as channels, the answer on the middle layer or per cell" {
    const a = std.testing.allocator;
    var deep = try make(a, .{ .kind = .history, .level = 1, .rows = 6, .test_rows = 2, .vol = .{ 3, 4, 5 } });
    defer deep.deinit(a);
    var flat = try make(a, .{ .kind = .history, .level = 1, .rows = 6, .test_rows = 2, .vol = .{ 3, 4, 5 }, .channels = true });
    defer flat.deinit(a);
    try std.testing.expectEqual(spec_mod.Grid{ .d = 3, .h = 4, .w = 5, .c = 1 }, deep.grid.?);
    try std.testing.expectEqual(spec_mod.Grid{ .h = 4, .w = 5, .c = 3 }, flat.grid.?);
    try std.testing.expectEqual(60, deep.inputs);
    try std.testing.expectEqual(120, deep.outputs);
    try std.testing.expectEqual(40, flat.outputs);
    try std.testing.expectEqual(20, deep.groups.len);
    try std.testing.expectEqual(40, deep.groups[0].start); // the middle layer
    try std.testing.expectEqual(0, flat.groups[0].start);
    // The same data both ways: board t, cell c.
    for (0..6) |row| for (0..3) |t| for (0..20) |cell| {
        try std.testing.expectEqual(deep.x[row * 60 + t * 20 + cell], flat.x[row * 60 + cell * 3 + t]);
    };
    // And the same answers, on the middle layer or per cell.
    for (0..6) |row| for (0..20) |cell| {
        try std.testing.expectEqual(deep.y[row * 120 + 40 + 2 * cell + 1], flat.y[row * 40 + 2 * cell + 1]);
    };
    // The window each rule needs: 9, 11 and 27 cells.
    try std.testing.expectEqual(9, @popCount(needs(.current)));
    try std.testing.expectEqual(11, @popCount(needs(.memory)));
    try std.testing.expectEqual(27, @popCount(needs(.spacetime)));
}
