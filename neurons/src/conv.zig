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

/// A cell of the grid: (z, y, x).
const Cell = struct { z: usize, y: usize, x: usize };

/// Where window position (kz, ky, kx) around `at` lands on the grid, or
/// null outside it (zero padding). The plain loops use it per position;
/// gather and scatterAdd hoist the same sums per layer and row (measured:
/// per position cost flat boards 5-11% on one thread).
inline fn source(g: Grid, cv: Conv, at: Cell, kz: usize, ky: usize, kx: usize) ?usize {
    const zz = @as(i64, @intCast(at.z)) + @as(i64, @intCast(kz)) - @as(i64, cv.kd / 2);
    const yy = @as(i64, @intCast(at.y)) + @as(i64, @intCast(ky)) - @as(i64, cv.k / 2);
    const xx = @as(i64, @intCast(at.x)) + @as(i64, @intCast(kx)) - @as(i64, cv.k / 2);
    if (zz < 0 or yy < 0 or xx < 0 or zz >= g.d or yy >= g.h or xx >= g.w) return null;
    return (@as(usize, @intCast(zz)) * g.h + @as(usize, @intCast(yy))) * g.w + @as(usize, @intCast(xx));
}

/// Offset of `a + i - r` (an index around `a`, reach r), or null outside 0..n.
inline fn around(a: usize, i: usize, r: u32, n: u32) ?usize {
    const v = @as(i64, @intCast(a)) + @as(i64, @intCast(i)) - @as(i64, r);
    return if (v < 0 or v >= n) null else @intCast(v);
}

/// Whether a layer is flat (one board, flat window): the fast paths are
/// compiled for it separately, so a flat board pays nothing for depth
/// (measured: a run-time depth loop cost flat boards 2-14%).
fn isFlat(g: Grid, cv: Conv) bool {
    return g.d == 1 and cv.kd == 1;
}

/// The kd × k × k patch around `at`, every input channel; zeros outside
/// the grid and outside the mask (so masked weights neither act nor learn).
fn gather(comptime T: type, comptime flat: bool, g: Grid, cv: Conv, at: Cell, in: []const T, patch: []T) void {
    const k = cv.k;
    const c = g.c;
    const kd: u32 = if (flat) 1 else cv.kd;
    var p: usize = 0;
    for (0..kd) |kz| {
        const zz = if (flat) 0 else around(at.z, kz, cv.kd / 2, g.d) orelse {
            @memset(patch[p * c ..][0 .. k * k * c], 0);
            p += k * k;
            continue;
        };
        for (0..k) |ky| {
            const yy = around(at.y, ky, k / 2, g.h) orelse {
                @memset(patch[p * c ..][0 .. k * c], 0);
                p += k;
                continue;
            };
            const row = (zz * g.h + yy) * g.w;
            for (0..k) |kx| {
                const dst = patch[p * c ..][0..c];
                if (around(at.x, kx, k / 2, g.w)) |xx| {
                    if (cv.seesAt(p)) @memcpy(dst, in[(row + xx) * c ..][0..c]) else @memset(dst, 0);
                } else @memset(dst, 0);
                p += 1;
            }
        }
    }
}

/// Adds a patch back onto the grid (the inverse of gather), skipping
/// positions outside the grid or the mask.
fn scatterAdd(comptime T: type, comptime flat: bool, g: Grid, cv: Conv, at: Cell, patch: []const T, out: []T) void {
    const k = cv.k;
    const c = g.c;
    const kd: u32 = if (flat) 1 else cv.kd;
    var p: usize = 0;
    for (0..kd) |kz| {
        const zz = if (flat) 0 else around(at.z, kz, cv.kd / 2, g.d) orelse {
            p += k * k;
            continue;
        };
        for (0..k) |ky| {
            const yy = around(at.y, ky, k / 2, g.h) orelse {
                p += k;
                continue;
            };
            const row = (zz * g.h + yy) * g.w;
            for (0..k) |kx| {
                defer p += 1;
                const xx = around(at.x, kx, k / 2, g.w) orelse continue;
                if (!cv.seesAt(p)) continue;
                const dst = out[(row + xx) * c ..][0..c];
                for (dst, patch[p * c ..][0..c]) |*o, v| o.* += v;
            }
        }
    }
}

/// Where cell `cell`'s weights start in the layer's weights: 0 for a shared
/// block (every cell uses the same); for an unshared one (locally
/// connected, `Conv.shared` false) each cell has its own [co][row].
fn cellW(g: Grid, cv: Conv, cell: usize) usize {
    return if (cv.shared) 0 else cell * cv.channels * cv.row(g.c);
}

/// The hub's input: the average of every cell of `in`, per channel.
fn hubMean(comptime T: type, g: Grid, in: []const T, out: []T) void {
    @memset(out[0..g.c], 0);
    const cells = g.cells();
    for (0..cells) |cell| for (out[0..g.c], in[cell * g.c ..][0..g.c]) |*o, v| {
        o.* += v;
    };
    const n: T = @floatFromInt(cells);
    for (out[0..g.c]) |*o| o.* /= n;
}

/// Adds the hub's share of the input gradient: the hub averages every
/// cell, so each cell gets `grad` (summed over every cell's reading of the
/// hub) divided by the number of cells.
fn hubSpread(comptime T: type, g: Grid, grad: []const T, d_in: []T) void {
    const n: T = @floatFromInt(g.cells());
    for (0..g.cells()) |cell| for (d_in[cell * g.c ..][0..g.c], grad[0..g.c]) |*o, v| {
        o.* += v / n;
    };
}
/// Where cell `cell`'s biases start (one per channel, per cell if unshared).
fn cellB(cv: Conv, cell: usize) usize {
    return if (cv.shared) 0 else cell * cv.channels;
}

/// Pre-activations: `z[cell·channels + c] = b[c] + Σ W[c][p][ci] · in[the
/// cell window position p lands on, ci]`, zero outside the grid (W and b
/// those of the cell when the layer is unshared). Cells in order
/// (z·h + y)·w + x.
pub fn forward(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    if (cv.row(g.c) > max_patch) return forwardPlain(T, g, cv, w, b, in, z);
    if (isFlat(g, cv)) forwardFast(T, true, g, cv, w, b, in, z) else forwardFast(T, false, g, cv, w, b, in, z);
}

fn forwardFast(comptime T: type, comptime flat: bool, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    const plen = cv.window() * g.c;
    // The row: the gathered window, then (with a hub) the average of every cell.
    const rlen = cv.row(g.c);
    var buf: [max_patch]T = undefined;
    const patch = buf[0..rlen];
    if (cv.hub) hubMean(T, g, in, patch[plen..]);
    const gd: u32 = if (flat) 1 else g.d;
    var cell: usize = 0;
    for (0..gd) |cz| for (0..g.h) |cy| for (0..g.w) |cx| {
        gather(T, flat, g, cv, .{ .z = cz, .y = cy, .x = cx }, in, patch[0..plen]);
        const wc = w[cellW(g, cv, cell)..];
        const bc = b[cellB(cv, cell)..];
        const zo = z[cell * cv.channels ..][0..cv.channels];
        for (zo, 0..) |*o, co| o.* = bc[co] + vdot(T, wc[co * rlen ..][0..rlen], patch);
        cell += 1;
    };
}

/// The same sums as plain loops (patches past `max_patch`, and the check
/// of the fast path).
fn forwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    const ci_n = g.c;
    const row = cv.row(ci_n);
    var mbuf: [spec.max_hub_channels]T = undefined;
    const mean = mbuf[0..if (cv.hub) ci_n else 0];
    if (cv.hub) hubMean(T, g, in, mean);
    var cell: usize = 0;
    for (0..g.d) |cz| for (0..g.h) |cy| for (0..g.w) |cx| {
        const at: Cell = .{ .z = cz, .y = cy, .x = cx };
        for (0..cv.channels) |co| {
            var sum: T = b[cellB(cv, cell) + co];
            var p: usize = 0;
            for (0..cv.kd) |kz| for (0..cv.k) |ky| for (0..cv.k) |kx| {
                defer p += 1;
                if (!cv.seesAt(p)) continue;
                const s = source(g, cv, at, kz, ky, kx) orelse continue;
                const bw = cellW(g, cv, cell) + co * row + p * ci_n;
                for (0..ci_n) |ci| sum += w[bw + ci] * in[s * ci_n + ci];
            };
            const bh = cellW(g, cv, cell) + co * row + cv.window() * ci_n;
            for (mean, 0..) |m, ci| sum += w[bh + ci] * m;
            z[cell * cv.channels + co] = sum;
        }
        cell += 1;
    };
}

/// Adds `scale ·` the gradient of the weights and biases for `d` (the loss
/// gradient at this layer's pre-activations) into gw and gb, and, when
/// `d_in` is given, sets it to the gradient at the layer's input (before
/// the slope of the layer below is applied).
pub fn backward(comptime T: type, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
    if (cv.row(g.c) > max_patch) return backwardPlain(T, g, cv, w, in, d, scale, gw, gb, d_in);
    if (isFlat(g, cv)) backwardFast(T, true, g, cv, w, in, d, scale, gw, gb, d_in) else backwardFast(T, false, g, cv, w, in, d, scale, gw, gb, d_in);
}

fn backwardFast(comptime T: type, comptime flat: bool, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
    const plen = cv.window() * g.c;
    const rlen = cv.row(g.c);
    var buf: [max_patch]T = undefined;
    var dbuf: [max_patch]T = undefined;
    var hbuf: [max_patch]T = undefined;
    const patch = buf[0..rlen];
    const dpatch = dbuf[0..rlen];
    // The hub's input (the average, as in forward), and its gradient summed
    // over every cell's reading of it.
    const hub_grad = hbuf[0..if (cv.hub) g.c else 0];
    if (cv.hub) hubMean(T, g, in, patch[plen..]);
    @memset(hub_grad, 0);
    if (d_in) |di| @memset(di[0..g.size()], 0);
    const gd: u32 = if (flat) 1 else g.d;
    var cell: usize = 0;
    for (0..gd) |cz| for (0..g.h) |cy| for (0..g.w) |cx| {
        const at: Cell = .{ .z = cz, .y = cy, .x = cx };
        gather(T, flat, g, cv, at, in, patch[0..plen]);
        if (d_in != null) @memset(dpatch, 0);
        const wo = cellW(g, cv, cell);
        const bo = cellB(cv, cell);
        const dc = d[cell * cv.channels ..][0..cv.channels];
        for (dc, 0..) |dv, co| {
            gb[bo + co] += scale * dv;
            vaxpy(T, gw[wo + co * rlen ..][0..rlen], scale * dv, patch);
            if (d_in != null) vaxpy(T, dpatch, dv, w[wo + co * rlen ..][0..rlen]);
        }
        if (d_in) |di| {
            scatterAdd(T, flat, g, cv, at, dpatch[0..plen], di);
            for (hub_grad, dpatch[plen..]) |*h, v| h.* += v;
        }
        cell += 1;
    };
    if (d_in) |di| if (cv.hub) hubSpread(T, g, hub_grad, di);
}

fn backwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
    const ci_n = g.c;
    const row = cv.row(ci_n);
    var mbuf: [spec.max_hub_channels]T = undefined;
    var hbuf: [spec.max_hub_channels]T = undefined;
    const mean = mbuf[0..if (cv.hub) ci_n else 0];
    const hub_grad = hbuf[0..mean.len];
    if (cv.hub) hubMean(T, g, in, mean);
    @memset(hub_grad, 0);
    if (d_in) |di| @memset(di[0..g.size()], 0);
    var cell: usize = 0;
    for (0..g.d) |cz| for (0..g.h) |cy| for (0..g.w) |cx| {
        const at: Cell = .{ .z = cz, .y = cy, .x = cx };
        for (0..cv.channels) |co| {
            const dv = d[cell * cv.channels + co];
            gb[cellB(cv, cell) + co] += scale * dv;
            var p: usize = 0;
            for (0..cv.kd) |kz| for (0..cv.k) |ky| for (0..cv.k) |kx| {
                defer p += 1;
                if (!cv.seesAt(p)) continue;
                const s = source(g, cv, at, kz, ky, kx) orelse continue;
                const bw = cellW(g, cv, cell) + co * row + p * ci_n;
                for (0..ci_n) |ci| gw[bw + ci] += scale * dv * in[s * ci_n + ci];
                if (d_in) |di| for (0..ci_n) |ci| {
                    di[s * ci_n + ci] += w[bw + ci] * dv;
                };
            };
            const bh = cellW(g, cv, cell) + co * row + cv.window() * ci_n;
            for (mean, hub_grad, 0..) |m, *h, ci| {
                gw[bh + ci] += scale * dv * m;
                h.* += w[bh + ci] * dv;
            }
        }
        cell += 1;
    };
    if (d_in) |di| if (cv.hub) hubSpread(T, g, hub_grad, di);
}

/// How much a trained conv layer `l` leans on each window position: the
/// mean |weight| over every input and output channel, per position
/// (kd·k·k values in window order (kz·k + ky)·k + kx), network 0. Train a
/// big square (or cube) block, read this, and the rule's neighbourhood
/// shows. Caller frees.
pub fn weightMap(gpa: std.mem.Allocator, s: spec.Spec, params: []const f32, l: usize) ![]f64 {
    const cv = s.layers[l].conv orelse return error.NotAConvLayer;
    const cin = s.gridIn(l).c;
    const kk = cv.window();
    const w = params[s.weightOffset(l)..s.biasOffset(l)];
    const map = try gpa.alloc(f64, kk);
    @memset(map, 0);
    // Unshared: every cell's copy counts.
    const copies = s.convCopies(l);
    // The window's weights only (a hub's follow them in each row).
    const row = cv.row(cin);
    const per = cv.channels * row;
    for (0..copies) |copy| for (0..cv.channels) |co| for (0..kk) |p| for (0..cin) |ci| {
        map[p] += @abs(w[copy * per + co * row + p * cin + ci]);
    };
    for (map) |*m| m.* /= @floatFromInt(copies * cv.channels * cin);
    return map;
}

/// A mask over a small window, side 2·reach + 1, as the cells of a wider
/// one of side `k` with the same centre (flat, or a cube when `solid`):
/// `out[(z·k + y)·k + x]`. For laying shapes of different reach side by
/// side (a rule's cells next to a read-off 5 x 5).
pub fn recentre(comptime k: u32, comptime solid: bool, mask: spec.Mask, reach: u32) [if (solid) k * k * k else k * k]bool {
    var cells: [if (solid) k * k * k else k * k]bool = @splat(false);
    const small = 2 * reach + 1;
    std.debug.assert(small <= k);
    const off = (k - small) / 2;
    const deep: u32 = if (solid) small else 1;
    var p: usize = 0;
    for (0..deep) |z| for (0..small) |y| for (0..small) |x| {
        const zz = if (solid) z + off else 0;
        if ((mask >> @intCast(p)) & 1 == 1) cells[(zz * k + y + off) * k + x + off] = true;
        p += 1;
    };
    return cells;
}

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

/// The window positions carrying at least `frac` of the largest weight in
/// `map`, as a patch mask (spec.Conv.mask).
pub fn maskFrom(map: []const f64, frac: f64) spec.Mask {
    std.debug.assert(map.len <= spec.max_mask_window);
    var top: f64 = 0;
    for (map) |m| top = @max(top, m);
    var mask: spec.Mask = 0;
    for (map, 0..) |m, p| if (m >= frac * top) {
        mask |= @as(spec.Mask, 1) << @intCast(p);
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
