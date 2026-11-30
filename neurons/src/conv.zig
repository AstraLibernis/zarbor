// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A conv layer ("block") for one row: units on an h × w grid with channels,
//! each seeing the k × k patch around its cell in the grid below, with the
//! same weights at every cell (spec.zig has the layout). Zero padding,
//! stride 1. Generic over the float type: the reference uses it in f64 for
//! the gradient check, the CPU backend in f32 per row. Patches up to
//! `max_patch` values are gathered once per cell and dotted 16 wide; larger
//! ones use plain loops (both tested equal). The card's versions are
//! shaders/nn_conv_*.comp.

const std = @import("std");
const spec = @import("spec.zig");
const Grid = spec.Grid;
const Conv = spec.Conv;

/// Patches up to this many values (k·k·c_in) take the fast path: the patch
/// is gathered once per cell, then each output channel is one vector dot
/// with its contiguous weights. Larger ones use the plain loops below.
pub const max_patch = 1024;

// Not rowmath's dot and axpy (four sums, fused multiply-add): with them the
// CPU trained conv layers 2.2% slower (life 16, 8,8 blocks; 2026-11-29).
fn vdot(comptime T: type, a: []const T, b: []const T) T {
    const n = 16;
    const V = @Vector(n, T);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + n <= a.len) : (i += n) acc += @as(V, a[i..][0..n].*) * @as(V, b[i..][0..n].*);
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// y += s * x
fn vaxpy(comptime T: type, y: []T, s: T, x: []const T) void {
    const n = 16;
    const V = @Vector(n, T);
    const sv: V = @splat(s);
    var i: usize = 0;
    while (i + n <= y.len) : (i += n) y[i..][0..n].* = @as(V, y[i..][0..n].*) + sv * @as(V, x[i..][0..n].*);
    while (i < y.len) : (i += 1) y[i] += s * x[i];
}

/// The k × k patch around (y, x), every input channel; zeros outside the
/// grid and outside the mask (so masked weights neither act nor learn).
fn gather(comptime T: type, g: Grid, cv: Conv, y: usize, x: usize, in: []const T, patch: []T) void {
    const k = cv.k;
    const r: i64 = @intCast(k / 2);
    for (0..k) |ky| for (0..k) |kx| {
        const dst = patch[(ky * k + kx) * g.c ..][0..g.c];
        const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
        const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
        if (!cv.sees(ky, kx) or yy < 0 or xx < 0 or yy >= g.h or xx >= g.w) {
            @memset(dst, 0);
        } else @memcpy(dst, in[(@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * g.c ..][0..g.c]);
    };
}

/// Adds a patch back onto the grid (the inverse of gather), skipping
/// positions outside the grid or the mask.
fn scatterAdd(comptime T: type, g: Grid, cv: Conv, y: usize, x: usize, patch: []const T, out: []T) void {
    const k = cv.k;
    const r: i64 = @intCast(k / 2);
    for (0..k) |ky| for (0..k) |kx| {
        const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
        const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
        if (!cv.sees(ky, kx) or yy < 0 or xx < 0 or yy >= g.h or xx >= g.w) continue;
        const dst = out[(@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * g.c ..][0..g.c];
        for (dst, patch[(ky * k + kx) * g.c ..][0..g.c]) |*o, p| o.* += p;
    };
}

/// Where cell `cell`'s weights start in the layer's weights: 0 for a shared
/// block (every cell uses the same); for an unshared one (locally
/// connected, `Conv.shared` false) each cell has its own [co][ky][kx][ci].
fn cellW(g: Grid, cv: Conv, cell: usize) usize {
    return if (cv.shared) 0 else cell * cv.channels * cv.k * cv.k * g.c;
}
/// Where cell `cell`'s biases start (one per channel, per cell if unshared).
fn cellB(cv: Conv, cell: usize) usize {
    return if (cv.shared) 0 else cell * cv.channels;
}

/// Pre-activations: `z[(y·w + x)·channels + c] = b[c] + Σ W[c][ky][kx][ci] ·
/// in[(y + ky - r, x + kx - r, ci)]`, r = k / 2, zero outside the grid (W
/// and b those of cell (y, x) when the layer is unshared).
pub fn forward(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    const plen = cv.k * cv.k * g.c;
    if (plen <= max_patch) {
        var buf: [max_patch]T = undefined;
        const patch = buf[0..plen];
        for (0..g.h) |y| for (0..g.w) |x| {
            gather(T, g, cv, y, x, in, patch);
            const cell = y * g.w + x;
            const wc = w[cellW(g, cv, cell)..];
            const bc = b[cellB(cv, cell)..];
            const zo = z[cell * cv.channels ..][0..cv.channels];
            for (zo, 0..) |*o, co| o.* = bc[co] + vdot(T, wc[co * plen ..][0..plen], patch);
        };
        return;
    }
    forwardPlain(T, g, cv, w, b, in, z);
}

/// The same sums as plain loops (patches past `max_patch`, and the check
/// of the fast path).
fn forwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    const k = cv.k;
    const r: i64 = k / 2;
    const ci_n = g.c;
    for (0..g.h) |y| for (0..g.w) |x| for (0..cv.channels) |co| {
        const cell = y * g.w + x;
        var sum: T = b[cellB(cv, cell) + co];
        for (0..k) |ky| {
            const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
            if (yy < 0 or yy >= g.h) continue;
            for (0..k) |kx| {
                const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
                if (xx < 0 or xx >= g.w or !cv.sees(ky, kx)) continue;
                const bi = (@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * ci_n;
                const bw = cellW(g, cv, cell) + ((co * k + ky) * k + kx) * ci_n;
                for (0..ci_n) |ci| sum += w[bw + ci] * in[bi + ci];
            }
        }
        z[(y * g.w + x) * cv.channels + co] = sum;
    };
}

/// Adds `scale ·` the gradient of the weights and biases for `d` (the loss
/// gradient at this layer's pre-activations) into gw and gb, and, when
/// `d_in` is given, sets it to the gradient at the layer's input (before
/// the slope of the layer below is applied).
pub fn backward(comptime T: type, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
    const plen = cv.k * cv.k * g.c;
    if (plen <= max_patch) {
        var buf: [max_patch]T = undefined;
        var dbuf: [max_patch]T = undefined;
        const patch = buf[0..plen];
        const dpatch = dbuf[0..plen];
        if (d_in) |di| @memset(di[0..g.size()], 0);
        for (0..g.h) |y| for (0..g.w) |x| {
            gather(T, g, cv, y, x, in, patch);
            if (d_in != null) @memset(dpatch, 0);
            const cell = y * g.w + x;
            const wo = cellW(g, cv, cell);
            const bo = cellB(cv, cell);
            const dc = d[cell * cv.channels ..][0..cv.channels];
            for (dc, 0..) |dv, co| {
                gb[bo + co] += scale * dv;
                vaxpy(T, gw[wo + co * plen ..][0..plen], scale * dv, patch);
                if (d_in != null) vaxpy(T, dpatch, dv, w[wo + co * plen ..][0..plen]);
            }
            if (d_in) |di| scatterAdd(T, g, cv, y, x, dpatch, di);
        };
        return;
    }
    backwardPlain(T, g, cv, w, in, d, scale, gw, gb, d_in);
}

fn backwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
    const k = cv.k;
    const r: i64 = k / 2;
    const ci_n = g.c;
    if (d_in) |di| @memset(di[0..g.size()], 0);
    for (0..g.h) |y| for (0..g.w) |x| for (0..cv.channels) |co| {
        const cell = y * g.w + x;
        const dv = d[cell * cv.channels + co];
        gb[cellB(cv, cell) + co] += scale * dv;
        for (0..k) |ky| {
            const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
            if (yy < 0 or yy >= g.h) continue;
            for (0..k) |kx| {
                const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
                if (xx < 0 or xx >= g.w or !cv.sees(ky, kx)) continue;
                const bi = (@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * ci_n;
                const bw = cellW(g, cv, cell) + ((co * k + ky) * k + kx) * ci_n;
                for (0..ci_n) |ci| gw[bw + ci] += scale * dv * in[bi + ci];
                if (d_in) |di| for (0..ci_n) |ci| {
                    di[bi + ci] += w[bw + ci] * dv;
                };
            }
        }
    };
}

/// How much a trained conv layer `l` leans on each window position: the
/// mean |weight| over every input and output channel, per position
/// (k·k values, row-major), network 0. Train a big square block, read
/// this, and the rule's neighbourhood shows. Caller frees.
pub fn weightMap(gpa: std.mem.Allocator, s: spec.Spec, params: []const f32, l: usize) ![]f64 {
    const cv = s.layers[l].conv orelse return error.NotAConvLayer;
    const cin = s.gridIn(l).c;
    const kk = cv.k * cv.k;
    const w = params[s.weightOffset(l)..s.biasOffset(l)];
    const map = try gpa.alloc(f64, kk);
    @memset(map, 0);
    // Unshared: every cell's copy counts.
    const copies = s.convCopies(l);
    const per = cv.channels * kk * cin;
    for (0..copies) |copy| for (0..cv.channels) |co| for (0..kk) |p| for (0..cin) |ci| {
        map[p] += @abs(w[copy * per + (co * kk + p) * cin + ci]);
    };
    for (map) |*m| m.* /= @floatFromInt(copies * cv.channels * cin);
    return map;
}

/// The window positions carrying at least `frac` of the largest weight in
/// `map`, as a patch mask (spec.Conv.mask).
pub fn maskFrom(map: []const f64, frac: f64) u64 {
    std.debug.assert(map.len <= 64);
    var top: f64 = 0;
    for (map) |m| top = @max(top, m);
    var mask: u64 = 0;
    for (map, 0..) |m, p| if (m >= frac * top) {
        mask |= @as(u64, 1) << @intCast(p);
    };
    return mask;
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
    for ([_]Grid{ .{ .h = 5, .w = 7, .c = 3 }, .{ .h = 4, .w = 4, .c = 17 }, .{ .h = 1, .w = 6, .c = 1 } }) |g| {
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
        }) |cv| {
            const plen = cv.k * cv.k * g.c;
            const copies: usize = if (cv.shared) 1 else g.h * g.w;
            const w = try a.alloc(f64, plen * cv.channels * copies);
            defer a.free(w);
            const b = try a.alloc(f64, cv.channels * copies);
            defer a.free(b);
            const in = try a.alloc(f64, g.size());
            defer a.free(in);
            const n_out = g.h * g.w * cv.channels;
            const d = try a.alloc(f64, n_out);
            defer a.free(d);
            for ([_][]f64{ w, b, in, d }) |s| for (s) |*v| {
                v.* = r.float(f64) * 2 - 1;
            };
            var z1: [17 * 7 * 5]f64 = undefined;
            var z2: [17 * 7 * 5]f64 = undefined;
            forward(f64, g, cv, w, b, in, z1[0..n_out]);
            forwardPlain(f64, g, cv, w, b, in, z2[0..n_out]);
            for (z1[0..n_out], z2[0..n_out]) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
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
