// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/challenges/volumes.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const rules = @import("zneuro").volumes.rules;
const validLevel = @import("zneuro").volumes.validLevel;
const step = @import("zneuro").volumes.step;
const make = @import("zneuro").volumes.make;
const alive = @import("zneuro").volumes.alive;

test "3D Life: a lone cell dies and nothing is born; five neighbours bear a cell, also through a corner" {
    const g: spec_mod.Grid = .{ .d = 5, .h = 5, .w = 5, .c = 1 };
    var vol: [125]f32 = @splat(0);
    var t: [250]f32 = undefined;
    const idx = struct {
        fn f(z: usize, y: usize, x: usize) usize {
            return (z * 5 + y) * 5 + x;
        }
    }.f;
    vol[idx(2, 2, 2)] = 1;
    step(rules[0], g, &vol, &t);
    for (0..125) |c| try std.testing.expect(!alive(&t, c));
    // Five live cells around the dead centre: one face, two edges, two
    // corners. The centre is born (5 of 26); a cell that sees 4 is not.
    vol = @splat(0);
    for ([_][3]usize{ .{ 1, 2, 2 }, .{ 1, 1, 2 }, .{ 3, 3, 2 }, .{ 1, 1, 1 }, .{ 3, 3, 3 } }) |p| vol[idx(p[0], p[1], p[2])] = 1;
    step(rules[0], g, &vol, &t);
    try std.testing.expect(alive(&t, idx(2, 2, 2)));
    // (1,1,2) is live and sees 2 of the others, (1,2,2) and (1,1,1): dies (S45).
    try std.testing.expect(!alive(&t, idx(1, 1, 2)));
    // Past the faces is dead: a corner cell of the volume sees at most 7.
    vol = @splat(1);
    step(rules[0], g, &vol, &t);
    try std.testing.expect(!alive(&t, idx(2, 2, 2))); // 26 live: dies
    try std.testing.expect(!alive(&t, idx(0, 0, 0))); // 7 live: dies
}

test "face, edge and corner rules count only their own neighbours" {
    const g: spec_mod.Grid = .{ .d = 3, .h = 3, .w = 3, .c = 1 };
    var t: [54]f32 = undefined;
    // Two face neighbours of the centre: born under faces (B2), not under
    // edges or corners (they see none).
    var vol: [27]f32 = @splat(0);
    vol[4] = 1; // (0,1,1): below the centre
    vol[22] = 1; // (2,1,1): above
    step(rules[1], g, &vol, &t);
    try std.testing.expect(alive(&t, 13));
    step(rules[2], g, &vol, &t);
    try std.testing.expect(!alive(&t, 13));
    step(rules[3], g, &vol, &t);
    try std.testing.expect(!alive(&t, 13));
    // Three corners: born under corners (B3) only.
    vol = @splat(0);
    for ([_]usize{ 0, 8, 26 }) |c| vol[c] = 1;
    step(rules[3], g, &vol, &t);
    try std.testing.expect(alive(&t, 13));
    step(rules[1], g, &vol, &t);
    try std.testing.expect(!alive(&t, 13));
    // Three edges, (0,0,1), (0,1,0), (1,0,0): born under edges only.
    vol = @splat(0);
    for ([_]usize{ 1, 3, 9 }) |c| vol[c] = 1;
    step(rules[2], g, &vol, &t);
    try std.testing.expect(alive(&t, 13));
    step(rules[3], g, &vol, &t);
    try std.testing.expect(!alive(&t, 13));
}

test "a volume set: shapes, grid, groups, both answers occur" {
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .volume, .level = 0, .rows = 20, .test_rows = 5, .vol = .{ 3, 4, 5 } });
    defer s.deinit(a);
    try std.testing.expectEqual(60, s.inputs);
    try std.testing.expectEqual(120, s.outputs);
    try std.testing.expectEqual(60, s.groups.len);
    try std.testing.expectEqual(spec_mod.Grid{ .d = 3, .h = 4, .w = 5, .c = 1 }, s.grid.?);
    var born: usize = 0;
    var dead: usize = 0;
    for (0..20 * 60) |c| {
        if (s.y[2 * c + 1] > 0.5) born += 1 else dead += 1;
    }
    try std.testing.expect(born > 0 and dead > 0);
    try std.testing.expect(!validLevel(.{ .kind = .volume, .level = 0, .vol = .{ 0, 4, 4 } }));
    try std.testing.expect(!validLevel(.{ .kind = .volume, .level = rules.len }));
}

test "whole-volume rules: the same neighbourhood, a different answer when the volume is crowded or the total odd" {
    const g: spec_mod.Grid = .{ .d = 5, .h = 5, .w = 5, .c = 1 };
    var t: [250]f32 = undefined;
    const centre = 62;
    // Five live cells around the dead centre (as in the 3D Life test): born
    // under 3D Life. 5 of 125 alive (4%): born under the 20% rule too.
    var vol: [125]f32 = @splat(0);
    for ([_]usize{ 37, 32, 92, 31, 93 }) |c| vol[c] = 1;
    step(rules[4], g, &vol, &t);
    try std.testing.expect(alive(&t, centre));
    // The same five, plus 26 live cells far away (31 of 125, 25%): the
    // centre's neighbourhood is unchanged, but the 20% rule bars the birth.
    var far = vol;
    var added: usize = 0;
    for (0..125) |c| {
        if (added == 26) break;
        const z = c / 25;
        if (z == 4 and far[c] == 0) {
            far[c] = 1;
            added += 1;
        }
    }
    // Layer 4 has 25 cells; the 26th comes from layer 0's far corner.
    if (added < 26) far[0] = 1;
    step(rules[0], g, &far, &t);
    try std.testing.expect(alive(&t, centre)); // plain 3D Life: still born
    step(rules[4], g, &far, &t);
    try std.testing.expect(!alive(&t, centre)); // crowded: not born
    // Odd total: every cell flips; even total: every cell stays.
    vol = @splat(0);
    vol[0] = 1;
    step(rules[6], g, &vol, &t);
    try std.testing.expect(!alive(&t, 0) and alive(&t, 1) and alive(&t, centre));
    vol[124] = 1;
    step(rules[6], g, &vol, &t);
    try std.testing.expect(alive(&t, 0) and !alive(&t, 1) and alive(&t, 124));
    try std.testing.expect(rules[4].global() and rules[6].global() and !rules[0].global());
}
