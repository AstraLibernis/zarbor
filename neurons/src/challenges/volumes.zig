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
//! read only the 6 face, 12 edge or 8 corner neighbours. Then rules that
//! also need the whole volume (plans/zarbor/archive/neurons-PLAN-2026-11-30.md H2), which no local window can
//! see: 3D Life with births only while the volume is under 20% alive,
//! 3D Life whose survivors die when the volume is over 30% alive, and
//! every cell flipping when the total number of live cells is odd.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("../engine/spec.zig");
const types = @import("challenge_types.zig");
const Challenge = types.Challenge;
const Set = types.Set;

pub const Rule = struct {
    name: []const u8,
    /// Which neighbours count (reach 1).
    solid: spec_mod.Solid,
    born: u32,
    survive: u32,
    /// Whole-volume terms (H2), on the share of the volume alive now:
    /// births only while it is below `born_below`; survivors die when it is
    /// above `survive_below` (1: no such term).
    born_below: f32 = 1,
    survive_below: f32 = 1,
    /// Every cell's next state is its own, flipped when the total number of
    /// live cells is odd (neighbours play no part).
    odd_flip: bool = false,

    /// The window a block needs to see this rule's local part: its
    /// neighbours and the cell itself, over 3 x 3 x 3.
    pub fn needs(r: Rule) spec_mod.Mask {
        return r.solid.mask(1);
    }

    /// Whether the rule needs the whole volume (no local window suffices).
    pub fn global(r: Rule) bool {
        return r.born_below < 1 or r.survive_below < 1 or r.odd_flip;
    }
};

pub const rules = [_]Rule{
    .{ .name = "3D Life B5/S45 (26 neighbours)", .solid = .cube, .born = 1 << 5, .survive = 1 << 4 | 1 << 5 },
    .{ .name = "faces (6 neighbours) B2/S12", .solid = .faces, .born = 1 << 2, .survive = 1 << 1 | 1 << 2 },
    .{ .name = "edges (12 neighbours) B3/S23", .solid = .edges, .born = 1 << 3, .survive = 1 << 2 | 1 << 3 },
    .{ .name = "corners (8 neighbours) B3/S23", .solid = .corners, .born = 1 << 3, .survive = 1 << 2 | 1 << 3 },
    .{ .name = "3D Life, births only while under 20% alive overall", .solid = .cube, .born = 1 << 5, .survive = 1 << 4 | 1 << 5, .born_below = 0.2 },
    .{ .name = "3D Life, survivors die when over 30% alive overall", .solid = .cube, .born = 1 << 5, .survive = 1 << 4 | 1 << 5, .survive_below = 0.3 },
    .{ .name = "flip every cell when the total alive is odd", .solid = .cube, .born = 0, .survive = 0, .odd_flip = true },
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
    // The whole volume now: live cells and their share.
    var total: usize = 0;
    for (vol[0..g.cells()]) |v| total += @intFromBool(v > 0.5);
    const share = @as(f32, @floatFromInt(total)) / @as(f32, @floatFromInt(g.cells()));
    var cell: usize = 0;
    for (0..g.d) |z| for (0..g.h) |y| for (0..g.w) |x| {
        if (rule.odd_flip) {
            const next = (vol[cell] > 0.5) != (total % 2 == 1);
            target[2 * cell] = if (next) 0 else 1;
            target[2 * cell + 1] = if (next) 1 else 0;
            cell += 1;
            continue;
        }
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
        const alive_now = vol[cell] > 0.5;
        const set = if (alive_now) rule.survive else rule.born;
        const allowed = if (alive_now) share <= rule.survive_below else share < rule.born_below;
        const next = (set >> live) & 1 == 1 and allowed;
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

pub fn alive(target: []const f32, cell: usize) bool {
    return target[2 * cell + 1] > 0.5;
}
