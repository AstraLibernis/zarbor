// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Rules on volumes (challenge kind `volume`): a stack of d boards, h × w
//! each (`Challenge.vol`), one step of a 3D cellular automaton. A cell's
//! next state follows from how many live cells it sees among its
//! neighbours of one kind (`spec.Solid` at reach 1, not counting itself):
//! born (dead now) or survives (alive now) when that count's bit is set.
//! Cells past every face are dead. One two-way answer per cell, scored like
//! the flat boards (cells right, volumes entirely right).
//!
//! Levels (`rules`): 3D Life B5/S45 over all 26 neighbours, and rules that
//! read only the 6 face, 12 edge or 8 corner neighbours.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const challenges = @import("challenges.zig");
const Challenge = challenges.Challenge;
const Set = challenges.Set;

pub const Rule = struct {
    name: []const u8,
    /// Which neighbours count (reach 1).
    solid: spec_mod.Solid,
    born: u32,
    survive: u32,

    /// The window a block needs to see this rule: its neighbours and the
    /// cell itself, over 3 x 3 x 3.
    pub fn needs(r: Rule) spec_mod.Mask {
        return r.solid.mask(1);
    }
};

pub const rules = [_]Rule{
    .{ .name = "3D Life B5/S45 (26 neighbours)", .solid = .cube, .born = 1 << 5, .survive = 1 << 4 | 1 << 5 },
    .{ .name = "faces (6 neighbours) B2/S12", .solid = .faces, .born = 1 << 2, .survive = 1 << 1 | 1 << 2 },
    .{ .name = "edges (12 neighbours) B3/S23", .solid = .edges, .born = 1 << 3, .survive = 1 << 2 | 1 << 3 },
    .{ .name = "corners (8 neighbours) B3/S23", .solid = .corners, .born = 1 << 3, .survive = 1 << 2 | 1 << 3 },
};

/// Largest side, and most cells, of a volume.
pub const max_side = 64;
pub const max_cells = 1 << 16;

pub fn validLevel(c: Challenge) bool {
    const v = c.vol;
    for (v) |s| if (s == 0 or s > max_side) return false;
    return c.level < rules.len and v[0] * v[1] * v[2] <= max_cells;
}

pub fn gridOf(c: Challenge) spec_mod.Grid {
    return .{ .d = c.vol[0], .h = c.vol[1], .w = c.vol[2], .c = 1 };
}

pub fn inputsOf(c: Challenge) u32 {
    return gridOf(c).cells();
}

/// One step of `rule` on a d × h × w volume (dead past every face), as a
/// two-way target per cell [dead, alive].
pub fn step(rule: Rule, g: spec_mod.Grid, vol: []const f32, target: []f32) void {
    const m = rule.solid.mask(1);
    const at = struct {
        fn f(v: []const f32, gg: spec_mod.Grid, z: i64, y: i64, x: i64) bool {
            if (z < 0 or y < 0 or x < 0 or z >= gg.d or y >= gg.h or x >= gg.w) return false;
            const i = (@as(usize, @intCast(z)) * gg.h + @as(usize, @intCast(y))) * gg.w + @as(usize, @intCast(x));
            return v[i] > 0.5;
        }
    }.f;
    var cell: usize = 0;
    for (0..g.d) |z| for (0..g.h) |y| for (0..g.w) |x| {
        var live: u5 = 0;
        var p: u7 = 0;
        for (0..3) |kz| for (0..3) |ky| for (0..3) |kx| {
            defer p += 1;
            if (p == 13 or (m >> p) & 1 == 0) continue; // 13: the cell itself
            const zz = @as(i64, @intCast(z)) + @as(i64, @intCast(kz)) - 1;
            const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - 1;
            const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - 1;
            if (at(vol, g, zz, yy, xx)) live += 1;
        };
        const set = if (vol[cell] > 0.5) rule.survive else rule.born;
        const next = (set >> live) & 1 == 1;
        target[2 * cell] = if (next) 0 else 1;
        target[2 * cell + 1] = if (next) 1 else 0;
        cell += 1;
    };
}

/// Training and test volumes: each its own density, 0.05 to 0.5, so
/// sparse volumes (where 3D Life's birth count of 5 occurs) and crowded
/// ones both appear. Caller deinits.
pub fn make(gpa: Allocator, c: Challenge) !Set {
    const g = gridOf(c);
    const cells = g.cells();
    const outs = 2 * cells;
    const x = try gpa.alloc(f32, c.rows * cells);
    errdefer gpa.free(x);
    const y = try gpa.alloc(f32, c.rows * outs);
    errdefer gpa.free(y);
    const tx = try gpa.alloc(f32, c.test_rows * cells);
    errdefer gpa.free(tx);
    const ty = try gpa.alloc(f32, c.test_rows * outs);
    errdefer gpa.free(ty);
    const groups = try gpa.alloc(spec_mod.Group, cells);
    errdefer gpa.free(groups);
    for (groups, 0..) |*gr, i| gr.* = .{ .start = @as(u32, @intCast(i)) * 2, .len = 2 };
    var prng: std.Random.DefaultPrng = .init(c.seed);
    const r = prng.random();
    const rule = rules[c.level];
    for ([_]bool{ false, true }) |is_test| {
        const n: usize = if (is_test) c.test_rows else c.rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        for (0..n) |i| {
            const xr = xs[i * cells ..][0..cells];
            const density = 0.05 + 0.45 * r.float(f32);
            for (xr) |*v| v.* = if (r.float(f32) < density) 1 else 0;
            step(rule, g, xr, ys[i * outs ..][0..outs]);
        }
    }
    return .{ .challenge = c, .inputs = cells, .x = x, .y = y, .tx = tx, .ty = ty, .outputs = outs, .groups = groups, .grid = g };
}

fn alive(target: []const f32, cell: usize) bool {
    return target[2 * cell + 1] > 0.5;
}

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
    try std.testing.expect(!validLevel(.{ .kind = .volume, .level = 4 }));
}
