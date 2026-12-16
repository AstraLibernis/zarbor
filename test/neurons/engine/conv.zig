// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/conv.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec = @import("zneuro").spec;
const Grid = @import("zneuro").spec.Grid;
const Conv = @import("zneuro").spec.Conv;
const max_patch = @import("zneuro").conv.max_patch;
const around = @import("zneuro").conv.around;
const forward = @import("zneuro").conv.forward;
const forwardPlain = @import("zneuro").conv.forwardPlain;
const backward = @import("zneuro").conv.backward;
const backwardPlain = @import("zneuro").conv.backwardPlain;
const weightMap = @import("zneuro").conv.weightMap;
const recentre = @import("zneuro").conv.recentre;
const maskFrom = @import("zneuro").conv.maskFrom;

test "recentre: a plus of reach 1 in a 5x5, the 3D plus in a 5x5x5" {
    const flat = recentre(5, false, spec.Patch.plus.mask(1), 1);
    var n: usize = 0;
    for (flat) |c| n += @intFromBool(c);
    try std.testing.expectEqual(5, n);
    try std.testing.expect(flat[12] and flat[7] and flat[11] and flat[13] and flat[17] and !flat[6] and !flat[0]);
    const cube = recentre(5, true, spec.Solid.faces.mask(1), 1);
    n = 0;
    for (cube) |c| n += @intFromBool(c);
    try std.testing.expectEqual(7, n);
    // The centre (2,2,2) and its six face neighbours.
    for ([_]usize{ 62, 37, 87, 57, 67, 61, 63 }) |i| try std.testing.expect(cube[i]);
    // A window as wide as the target is itself.
    const same = recentre(5, false, spec.Patch.star.mask(2), 2);
    try std.testing.expect(same[0] and same[24] and same[12] and !same[1]);
}

test "weightMap and maskFrom: a block that only uses the plus gives back the plus" {
    const a = std.testing.allocator;
    const g: Grid = .{ .h = 4, .w = 4, .c = 2 };
    const s: spec.Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{.convOn(g, 3, 3, .identity)}, .loss = .mse };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    @memset(params, 0.01);
    // Big weights at the plus positions only.
    const plus = spec.Patch.plus.mask(1);
    for (0..3) |co| for (0..9) |p| for (0..2) |ci| {
        if ((plus >> @intCast(p)) & 1 == 1) params[(co * 9 + p) * 2 + ci] = if (ci == 0) -0.8 else 0.6;
    };
    const map = try weightMap(a, s, params, 0);
    defer a.free(map);
    try std.testing.expectApproxEqAbs(0.7, map[4], 1e-6);
    try std.testing.expectApproxEqAbs(0.01, map[0], 1e-6);
    try std.testing.expectEqual(plus, maskFrom(map, 0.3));
}

test "the fast path (gathered patches, vector dots) equals the plain loops" {
    const a = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(3);
    const r = prng.random();
    // Odd sizes; channels around and past the 16-wide vectors.
    // Flat boards and volumes; flat and solid windows on each.
    for ([_]Grid{ .{ .h = 5, .w = 7, .c = 3 }, .{ .h = 4, .w = 4, .c = 17 }, .{ .h = 1, .w = 6, .c = 1 }, .{ .d = 3, .h = 4, .w = 5, .c = 2 }, .{ .d = 4, .h = 3, .w = 2, .c = 17 } }) |g| {
        for ([_]Conv{
            .{ .channels = 4, .k = 3 },
            .{ .channels = 2, .k = 1 },
            .{ .channels = 3, .k = 5 },
            spec.Patch.plus.conv(3, 1),
            spec.Patch.star.conv(2, 2),
            spec.Patch.above.conv(4, 1),
            // Locally connected: every cell its own weights.
            .{ .channels = 4, .k = 3, .shared = false },
            .{ .channels = 2, .k = 5, .mask = spec.Patch.star.mask(2), .shared = false },
            // Solid windows (past max_patch with 17 channels, and the 5x5x5 ball).
            .{ .channels = 3, .k = 3, .kd = 3 },
            spec.Solid.faces.conv(2, 1),
            spec.Solid.corners.conv(3, 1),
            spec.Solid.ball.conv(2, 2),
            .{ .channels = 2, .k = 3, .kd = 3, .mask = spec.Solid.edges.mask(1), .shared = false },
            .{ .channels = 2, .k = 1, .kd = 3 },
            // Hubs: on a square, a masked solid, unshared, and a 1x1.
            .{ .channels = 3, .k = 3, .hub = true },
            .{ .channels = 2, .k = 3, .kd = 3, .mask = spec.Solid.faces.mask(1), .hub = true },
            .{ .channels = 2, .k = 3, .shared = false, .hub = true },
            .{ .channels = 4, .k = 1, .hub = true },
        }) |cv| {
            const row = cv.row(g.c);
            const copies: usize = if (cv.shared) 1 else g.cells();
            const w = try a.alloc(f64, row * cv.channels * copies);
            defer a.free(w);
            const b = try a.alloc(f64, cv.channels * copies);
            defer a.free(b);
            const in = try a.alloc(f64, g.size());
            defer a.free(in);
            const n_out = g.cells() * cv.channels;
            const d = try a.alloc(f64, n_out);
            defer a.free(d);
            for ([_][]f64{ w, b, in, d }) |s| for (s) |*v| {
                v.* = r.float(f64) * 2 - 1;
            };
            const z1 = try a.alloc(f64, n_out);
            defer a.free(z1);
            const z2 = try a.alloc(f64, n_out);
            defer a.free(z2);
            forward(f64, g, cv, w, b, in, z1);
            forwardPlain(f64, g, cv, w, b, in, z2);
            for (z1, z2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
            const gw1 = try a.alloc(f64, w.len);
            defer a.free(gw1);
            const gw2 = try a.alloc(f64, w.len);
            defer a.free(gw2);
            const gb1 = try a.alloc(f64, b.len);
            defer a.free(gb1);
            const gb2 = try a.alloc(f64, b.len);
            defer a.free(gb2);
            for ([_][]f64{ gw1, gw2, gb1, gb2 }) |s| @memset(s, 0);
            const di1 = try a.alloc(f64, g.size());
            defer a.free(di1);
            const di2 = try a.alloc(f64, g.size());
            defer a.free(di2);
            backward(f64, g, cv, w, in, d, 0.5, gw1, gb1, di1);
            backwardPlain(f64, g, cv, w, in, d, 0.5, gw2, gb2, di2);
            for (gw1, gw2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
            for (gb1, gb2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
            for (di1, di2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
        }
    }
}

test "a masked patch ignores the weights it does not see, and gives them no gradient" {
    // A plus: corners masked out. Weights of 1 everywhere, corners too.
    const g: Grid = .{ .h = 3, .w = 3, .c = 1 };
    const cv = spec.Patch.plus.conv(1, 1);
    try std.testing.expectEqual(5, cv.seen());
    const w: [9]f32 = @splat(1);
    const b = [_]f32{0};
    const in: [9]f32 = @splat(1);
    var z: [9]f32 = undefined;
    forward(f32, g, cv, &w, &b, &in, &z);
    // Centre: itself + 4 neighbours; a corner cell: itself + 2.
    try std.testing.expectEqual(5, z[4]);
    try std.testing.expectEqual(3, z[0]);
    var gw: [9]f32 = @splat(0);
    var gb = [_]f32{0};
    const d: [9]f32 = @splat(1);
    backward(f32, g, cv, &w, &in, &d, 1, &gw, &gb, null);
    for ([_]usize{ 0, 2, 6, 8 }) |corner| try std.testing.expectEqual(0, gw[corner]);
    try std.testing.expect(gw[4] > 0);
}

test "patch shapes: counts and the lopsided ones" {
    try std.testing.expectEqual(9, spec.Patch.square.conv(1, 1).seen());
    try std.testing.expectEqual(5, spec.Patch.plus.conv(1, 1).seen());
    try std.testing.expectEqual(5, spec.Patch.x.conv(1, 1).seen());
    try std.testing.expectEqual(13, spec.Patch.diamond.conv(1, 2).seen());
    try std.testing.expectEqual(17, spec.Patch.star.conv(1, 2).seen());
    // above: the 3 cells of the row above and the cell itself.
    const a = spec.Patch.above.conv(1, 1);
    try std.testing.expectEqual(4, a.seen());
    try std.testing.expect(a.sees(0, 0) and a.sees(0, 2) and a.sees(1, 1) and !a.sees(1, 0) and !a.sees(2, 1));
    // Two rows above (10) and the centre row up to the centre (3).
    try std.testing.expectEqual(13, spec.Patch.upper_half.conv(1, 2).seen());
}

test "a 3x3 conv of ones counts the live neighbours (and itself)" {
    // One channel in, one out, all weights 1, bias 0: each cell's sum of its
    // 3x3 patch, with zeros past the edge.
    const g: Grid = .{ .h = 3, .w = 3, .c = 1 };
    const cv: Conv = .{ .channels = 1, .k = 3 };
    const w: [9]f32 = @splat(1);
    const b = [_]f32{0};
    const in = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1 }; // the diagonal
    var z: [9]f32 = undefined;
    forward(f32, g, cv, &w, &b, &in, &z);
    try std.testing.expectEqualSlices(f32, &.{ 2, 2, 1, 2, 3, 2, 1, 2, 2 }, &z);
}

test "unshared with every cell's copy equal is the shared block; its gradients sum to the shared one" {
    const a = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(9);
    const r = prng.random();
    const g: Grid = .{ .h = 4, .w = 5, .c = 3 };
    const cells = g.h * g.w;
    const sh: Conv = .{ .channels = 2, .k = 3, .mask = spec.Patch.plus.mask(1) };
    var un = sh;
    un.shared = false;
    const plen = sh.k * sh.k * g.c;
    const w = try a.alloc(f64, plen * sh.channels);
    defer a.free(w);
    const b = try a.alloc(f64, sh.channels);
    defer a.free(b);
    const in = try a.alloc(f64, g.size());
    defer a.free(in);
    const d = try a.alloc(f64, cells * sh.channels);
    defer a.free(d);
    for ([_][]f64{ w, b, in, d }) |s| for (s) |*v| {
        v.* = r.float(f64) * 2 - 1;
    };
    // Every cell's copy the same.
    const wu = try a.alloc(f64, w.len * cells);
    defer a.free(wu);
    const bu = try a.alloc(f64, b.len * cells);
    defer a.free(bu);
    for (0..cells) |c| {
        @memcpy(wu[c * w.len ..][0..w.len], w);
        @memcpy(bu[c * b.len ..][0..b.len], b);
    }
    const z1 = try a.alloc(f64, d.len);
    defer a.free(z1);
    const z2 = try a.alloc(f64, d.len);
    defer a.free(z2);
    forward(f64, g, sh, w, b, in, z1);
    forward(f64, g, un, wu, bu, in, z2);
    for (z1, z2) |p, q| try std.testing.expectApproxEqAbs(p, q, 1e-12);

    const gw = try a.alloc(f64, w.len);
    defer a.free(gw);
    const gb = try a.alloc(f64, b.len);
    defer a.free(gb);
    const gwu = try a.alloc(f64, wu.len);
    defer a.free(gwu);
    const gbu = try a.alloc(f64, bu.len);
    defer a.free(gbu);
    for ([_][]f64{ gw, gb, gwu, gbu }) |s| @memset(s, 0);
    const di1 = try a.alloc(f64, g.size());
    defer a.free(di1);
    const di2 = try a.alloc(f64, g.size());
    defer a.free(di2);
    backward(f64, g, sh, w, in, d, 1, gw, gb, di1);
    backward(f64, g, un, wu, in, d, 1, gwu, gbu, di2);
    for (di1, di2) |p, q| try std.testing.expectApproxEqAbs(p, q, 1e-12);
    for (gw, 0..) |want, i| {
        var sum: f64 = 0;
        for (0..cells) |c| sum += gwu[c * w.len + i];
        try std.testing.expectApproxEqAbs(want, sum, 1e-12);
    }
    for (gb, 0..) |want, i| {
        var sum: f64 = 0;
        for (0..cells) |c| sum += gbu[c * b.len + i];
        try std.testing.expectApproxEqAbs(want, sum, 1e-12);
    }
    // And a copy really is a cell's own: changing one cell's weights moves
    // that cell's outputs only.
    wu[7 * w.len] += 1;
    forward(f64, g, un, wu, bu, in, z2);
    for (0..cells) |c| for (0..sh.channels) |co| {
        const i = c * sh.channels + co;
        if (c == 7 and co == 0) continue;
        try std.testing.expectApproxEqAbs(z1[i], z2[i], 1e-12);
    };
    // The changed weight is cell 7's first (corner, masked for the plus):
    // move a seen one, the centre, and cell 7 must move.
    wu[7 * w.len] -= 1;
    const centre = (1 * sh.k + 1) * g.c;
    wu[7 * w.len + centre] += 1;
    bu[7 * b.len + 1] += 0.5;
    forward(f64, g, un, wu, bu, in, z2);
    try std.testing.expect(@abs(z2[7 * sh.channels] - z1[7 * sh.channels]) > 1e-6 or in[7] == 0);
    try std.testing.expectApproxEqAbs(z1[7 * sh.channels + 1] + 0.5, z2[7 * sh.channels + 1], 1e-12);
}

test "a 3x3x3 block of ones counts the live cells around a cell in a volume" {
    // One channel in, one out, all weights 1, bias 0: each cell's sum of its
    // 3x3x3 patch, zeros past every face.
    const g: Grid = .{ .d = 3, .h = 3, .w = 3, .c = 1 };
    const cv: Conv = .{ .channels = 1, .k = 3, .kd = 3 };
    const w: [27]f32 = @splat(1);
    const b = [_]f32{0};
    // The space diagonal (0,0,0), (1,1,1), (2,2,2).
    var in: [27]f32 = @splat(0);
    for (0..3) |i| in[(i * 3 + i) * 3 + i] = 1;
    var z: [27]f32 = undefined;
    forward(f32, g, cv, &w, &b, &in, &z);
    try std.testing.expectEqual(3, z[13]); // the centre sees all three
    try std.testing.expectEqual(2, z[0]); // a corner: itself and the centre
    try std.testing.expectEqual(1, z[2]); // (0,0,2): only the centre
    try std.testing.expectEqual(1, z[(2 * 3 + 0) * 3 + 0]); // (2,0,0): only the centre
    // A column reads straight through the depth only: (z, y, x) sees
    // (z - 1, y, x), itself and (z + 1, y, x).
    const col = spec.Solid.column.conv(1, 1);
    forward(f32, g, col, &w, &b, &in, &z);
    try std.testing.expectEqual(1, z[0]); // (0,0,0): itself
    try std.testing.expectEqual(1, z[13]); // (1,1,1): itself; (0,1,1), (2,1,1) dead
    try std.testing.expectEqual(1, z[(1 * 3 + 0) * 3 + 0]); // (1,0,0): (0,0,0) below it
    try std.testing.expectEqual(0, z[(1 * 3 + 0) * 3 + 1]); // (1,0,1): nothing in its column

    // A reach-2 ball over a full 5x5x5 volume: the centre sees the 33 cells
    // within distance 2, many of them past mask bit 64; a corner (0,0,0)
    // sees the 11 with all offsets >= 0 (itself, 3 at one step, 3 at two
    // steps on an axis, 3 on a face diagonal, 1 on the space diagonal).
    const g5: Grid = .{ .d = 5, .h = 5, .w = 5, .c = 1 };
    const ball = spec.Solid.ball.conv(1, 2);
    const w5: [125]f32 = @splat(1);
    const full: [125]f32 = @splat(1);
    var z5: [125]f32 = undefined;
    forward(f32, g5, ball, &w5, &b, &full, &z5);
    try std.testing.expectEqual(33, z5[62]);
    try std.testing.expectEqual(11, z5[0]);
    forwardPlain(f32, g5, ball, &w5, &b, &full, &z5);
    try std.testing.expectEqual(33, z5[62]);
}

test "solid shapes: counts at reach 1 and 2, the cell itself always in" {
    const Solid = spec.Solid;
    const want1 = [_]u32{ 27, 7, 13, 9, 27, 7, 9, 3 };
    const want2 = [_]u32{ 125, 13, 25, 17, 53, 33, 25, 5 };
    inline for (@typeInfo(Solid).@"enum".field_names, 0..) |name, i| {
        const s: Solid = @field(Solid, name);
        try std.testing.expectEqual(want1[i], s.conv(1, 1).seen());
        try std.testing.expectEqual(want2[i], s.conv(1, 2).seen());
        // The centre: position (r·k + r)·k + r.
        try std.testing.expect(s.conv(1, 1).seesAt(13) and s.conv(1, 2).seesAt(62));
    }
    // Faces, edges and corners split the 26 neighbours at reach 1.
    const f = Solid.faces.mask(1);
    const e = Solid.edges.mask(1);
    const c = Solid.corners.mask(1);
    const centre: spec.Mask = 1 << 13;
    try std.testing.expectEqual(Solid.cube.mask(1), f | e | c);
    try std.testing.expectEqual(centre, f & e);
    try std.testing.expectEqual(centre, e & c);
    try std.testing.expectEqual(centre, f & c);
}

test "a hub gives every cell the average of the whole grid, however far, and spreads its gradient evenly" {
    // A 1x1 window with weight 0 and a hub with weight 1: every cell's
    // output is the grid's average, whatever its own cell holds.
    const g: Grid = .{ .d = 2, .h = 4, .w = 4, .c = 1 };
    const cv: Conv = .{ .channels = 1, .k = 1, .hub = true };
    try std.testing.expectEqual(2, cv.row(1));
    const w = [_]f32{ 0, 1 }; // window, then hub
    const b = [_]f32{0};
    var in: [32]f32 = @splat(0);
    in[31] = 1; // one live cell, in the far corner
    var z: [32]f32 = undefined;
    forward(f32, g, cv, &w, &b, &in, &z);
    for (z) |v| try std.testing.expectApproxEqAbs(1.0 / 32.0, v, 1e-7);
    forwardPlain(f32, g, cv, &w, &b, &in, &z);
    for (z) |v| try std.testing.expectApproxEqAbs(1.0 / 32.0, v, 1e-7);
    // Gradient 1 at every output: the hub weight's gradient is the sum of
    // every cell's average (32 / 32 = 1); every input gets 32 readings of
    // the hub, each worth 1/32 of it: 1.
    var gw: [2]f32 = @splat(0);
    var gb = [_]f32{0};
    var di: [32]f32 = undefined;
    const d: [32]f32 = @splat(1);
    backward(f32, g, cv, &w, &in, &d, 1, &gw, &gb, &di);
    try std.testing.expectApproxEqAbs(1, gw[1], 1e-6);
    for (di) |v| try std.testing.expectApproxEqAbs(1, v, 1e-6);
}
