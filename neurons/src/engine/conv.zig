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
pub fn forwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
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

pub fn backwardPlain(comptime T: type, g: Grid, cv: Conv, w: []const T, in: []const T, d: []const T, scale: T, gw: []T, gb: []T, d_in: ?[]T) void {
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
