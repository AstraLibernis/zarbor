// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Rules that depend on the past (challenge kind `history`, docs/archive/PLAN-2026-11-30.md
//! D2d): the last three boards of a flat game, two steps ago, one step ago
//! and now, and the next board to predict. Two ways to hand the network
//! the same three boards (`Challenge.channels`):
//!
//! - time as depth: a volume 3 boards deep, layers in time order (0: two
//!   steps ago, 1: one step ago, 2: now). The answer is read on the
//!   middle layer, where a 3-deep window centred on a cell sees all three
//!   boards; the other layers' outputs carry no loss.
//! - time as channels: one flat board, every cell holding its three values
//!   over time (channel 0: two steps ago, ..., 2: now); an answer per cell.
//!
//! Levels (`rules`): plain Life on the current board (no past needed);
//! Life with memory (no birth where the cell was alive in either earlier
//! board); Life over space and time (B5/S45 on the 26 cells around the
//! current cell in the 3 x 3 x 3 block of space and time).

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("../engine/spec.zig");
const types = @import("challenge_types.zig");
const Challenge = types.Challenge;
const Set = types.Set;

/// Boards per history.
pub const depth = 3;

pub const Rule = enum {
    /// Life on the current board; the past plays no part.
    current,
    /// Life on the current board, but nothing is born where the cell was
    /// alive one or two steps ago.
    memory,
    /// The live cells among the 26 around the current cell in space and
    /// time (the 8 neighbours now, and the 9 cells of each earlier board):
    /// born on 5, survives on 4 or 5.
    spacetime,

    pub fn name(r: Rule) []const u8 {
        return switch (r) {
            .current => "plain Life on the current board",
            .memory => "Life with memory (no birth where it lived before)",
            .spacetime => "Life over space and time (26 cells, B5/S45)",
        };
    }
};

pub const rules = std.enums.values(Rule);

/// The window over (time, y, x) that a block needs for each rule when time
/// is depth and the answer is read on the middle layer: bit
/// (t·3 + ky)·3 + kx, t = 2 the current board.
pub fn needs(r: Rule) spec_mod.Mask {
    const now: spec_mod.Mask = 0x1ff << 18; // the current board's 3 x 3
    const past: spec_mod.Mask = (1 << 4) | (1 << 13); // the cell itself, one and two steps ago
    return switch (r) {
        .current => now,
        .memory => now | past,
        .spacetime => (1 << 27) - 1,
    };
}

pub const max_side = 64;

pub fn validLevel(c: Challenge) bool {
    return c.level < rules.len and c.vol[1] >= 3 and c.vol[2] >= 3 and c.vol[1] <= max_side and c.vol[2] <= max_side;
}

/// The inputs' grid: 3 deep with one value per cell, or flat with 3.
pub fn gridOf(c: Challenge) spec_mod.Grid {
    return if (c.channels) .{ .h = c.vol[1], .w = c.vol[2], .c = depth } else .{ .d = depth, .h = c.vol[1], .w = c.vol[2], .c = 1 };
}

pub fn inputsOf(c: Challenge) u32 {
    return depth * c.vol[1] * c.vol[2];
}

/// Outputs per row: a two-way answer per cell of the input grid (every
/// layer's cells when time is depth; only the middle layer's carry loss).
pub fn outputsOf(c: Challenge) u32 {
    return 2 * gridOf(c).cells();
}

/// The next board from three boards in time order (each h × w, 1 alive):
/// `next[y·w + x]`.
pub fn step(rule: Rule, h: u32, w: u32, boards: [depth][]const f32, next: []bool) void {
    const at = struct {
        fn f(b: []const f32, hh: u32, ww: u32, y: i64, x: i64) bool {
            if (y < 0 or x < 0 or y >= hh or x >= ww) return false;
            return b[@as(usize, @intCast(y)) * ww + @as(usize, @intCast(x))] > 0.5;
        }
    }.f;
    for (0..h) |y| for (0..w) |x| {
        const yi: i64 = @intCast(y);
        const xi: i64 = @intCast(x);
        const cell = y * w + x;
        // Live cells around the cell in each board (the cell itself apart).
        var around: [depth]u32 = @splat(0);
        for (boards, 0..) |b, t| for ([_]i64{ -1, 0, 1 }) |dy| for ([_]i64{ -1, 0, 1 }) |dx| {
            if (dy == 0 and dx == 0) continue;
            if (at(b, h, w, yi + dy, xi + dx)) around[t] += 1;
        };
        const was = [depth]bool{ boards[0][cell] > 0.5, boards[1][cell] > 0.5, boards[2][cell] > 0.5 };
        const now = was[2];
        const n = around[2];
        next[cell] = switch (rule) {
            .current => n == 3 or (now and n == 2),
            .memory => if (now) n == 2 or n == 3 else n == 3 and !was[0] and !was[1],
            .spacetime => blk: {
                const total = around[0] + around[1] + around[2] + @intFromBool(was[0]) + @intFromBool(was[1]);
                break :blk if (now) total == 4 or total == 5 else total == 5;
            },
        };
    };
}

/// Training and test histories: three independent random boards each (own
/// densities, 0.1 to 0.5), and the rule's next board. Caller deinits.
pub fn make(gpa: Allocator, c: Challenge) !Set {
    const h = c.vol[1];
    const w = c.vol[2];
    const hw = h * w;
    const xin = inputsOf(c);
    const outs = outputsOf(c);
    const x = try gpa.alloc(f32, c.rows * xin);
    errdefer gpa.free(x);
    const y = try gpa.alloc(f32, c.rows * outs);
    errdefer gpa.free(y);
    const tx = try gpa.alloc(f32, c.test_rows * xin);
    errdefer gpa.free(tx);
    const ty = try gpa.alloc(f32, c.test_rows * outs);
    errdefer gpa.free(ty);
    // One softmax per board cell: on the middle layer when time is depth.
    const groups = try gpa.alloc(spec_mod.Group, hw);
    errdefer gpa.free(groups);
    const first: u32 = if (c.channels) 0 else 2 * hw;
    for (groups, 0..) |*gr, i| gr.* = .{ .start = first + 2 * @as(u32, @intCast(i)), .len = 2 };
    const boards = try gpa.alloc(f32, depth * hw);
    defer gpa.free(boards);
    const next = try gpa.alloc(bool, hw);
    defer gpa.free(next);
    var prng: std.Random.DefaultPrng = .init(c.seed);
    const r = prng.random();
    const rule = rules[c.level];
    for ([_]bool{ false, true }) |is_test| {
        const n: usize = if (is_test) c.test_rows else c.rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        @memset(ys, 0);
        for (0..n) |i| {
            for (0..depth) |t| {
                const density = 0.1 + 0.4 * r.float(f32);
                for (boards[t * hw ..][0..hw]) |*v| v.* = if (r.float(f32) < density) 1 else 0;
            }
            step(rule, h, w, .{ boards[0..hw], boards[hw..][0..hw], boards[2 * hw ..][0..hw] }, next);
            const xr = xs[i * xin ..][0..xin];
            if (c.channels) {
                for (0..hw) |cell| for (0..depth) |t| {
                    xr[cell * depth + t] = boards[t * hw + cell];
                };
            } else @memcpy(xr, boards);
            const yr = ys[i * outs ..][0..outs];
            for (next, 0..) |alive, cell| {
                yr[first + 2 * cell] = if (alive) 0 else 1;
                yr[first + 2 * cell + 1] = if (alive) 1 else 0;
            }
        }
    }
    return .{ .challenge = c, .inputs = xin, .x = x, .y = y, .tx = tx, .ty = ty, .outputs = outs, .groups = groups, .grid = gridOf(c) };
}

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
