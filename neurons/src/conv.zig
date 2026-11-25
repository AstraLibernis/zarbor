// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A conv layer ("block") for one row: units on an h × w grid with channels,
//! each seeing the k × k patch around its cell in the grid below, with the
//! same weights at every cell (spec.zig has the layout). Zero padding,
//! stride 1. Plain loops, generic over the float type: the reference uses
//! them in f64 for the gradient check, and the CPU backend in f32 per row.

const std = @import("std");
const spec = @import("spec.zig");
const Grid = spec.Grid;
const Conv = spec.Conv;

/// Patches up to this many values (k·k·c_in) take the fast path: the patch
/// is gathered once per cell, then each output channel is one vector dot
/// with its contiguous weights. Larger ones use the plain loops below.
pub const max_patch = 1024;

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

/// The k × k patch around (y, x), every input channel, zeros outside.
fn gather(comptime T: type, g: Grid, k: usize, y: usize, x: usize, in: []const T, patch: []T) void {
    const r: i64 = @intCast(k / 2);
    for (0..k) |ky| for (0..k) |kx| {
        const dst = patch[(ky * k + kx) * g.c ..][0..g.c];
        const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
        const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
        if (yy < 0 or xx < 0 or yy >= g.h or xx >= g.w) {
            @memset(dst, 0);
        } else @memcpy(dst, in[(@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * g.c ..][0..g.c]);
    };
}

/// Adds a patch back onto the grid (the inverse of gather), skipping
/// positions outside it.
fn scatterAdd(comptime T: type, g: Grid, k: usize, y: usize, x: usize, patch: []const T, out: []T) void {
    const r: i64 = @intCast(k / 2);
    for (0..k) |ky| for (0..k) |kx| {
        const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
        const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
        if (yy < 0 or xx < 0 or yy >= g.h or xx >= g.w) continue;
        const dst = out[(@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * g.c ..][0..g.c];
        for (dst, patch[(ky * k + kx) * g.c ..][0..g.c]) |*o, p| o.* += p;
    };
}

/// Pre-activations: `z[(y·w + x)·channels + c] = b[c] + Σ W[c][ky][kx][ci] ·
/// in[(y + ky - r, x + kx - r, ci)]`, r = k / 2, zero outside the grid.
pub fn forward(comptime T: type, g: Grid, cv: Conv, w: []const T, b: []const T, in: []const T, z: []T) void {
    const plen = cv.k * cv.k * g.c;
    if (plen <= max_patch) {
        var buf: [max_patch]T = undefined;
        const patch = buf[0..plen];
        for (0..g.h) |y| for (0..g.w) |x| {
            gather(T, g, cv.k, y, x, in, patch);
            const zo = z[(y * g.w + x) * cv.channels ..][0..cv.channels];
            for (zo, 0..) |*o, co| o.* = b[co] + vdot(T, w[co * plen ..][0..plen], patch);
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
        var sum: T = b[co];
        for (0..k) |ky| {
            const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
            if (yy < 0 or yy >= g.h) continue;
            for (0..k) |kx| {
                const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
                if (xx < 0 or xx >= g.w) continue;
                const bi = (@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * ci_n;
                const bw = ((co * k + ky) * k + kx) * ci_n;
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
            gather(T, g, cv.k, y, x, in, patch);
            if (d_in != null) @memset(dpatch, 0);
            const dc = d[(y * g.w + x) * cv.channels ..][0..cv.channels];
            for (dc, 0..) |dv, co| {
                gb[co] += scale * dv;
                vaxpy(T, gw[co * plen ..][0..plen], scale * dv, patch);
                if (d_in != null) vaxpy(T, dpatch, dv, w[co * plen ..][0..plen]);
            }
            if (d_in) |di| scatterAdd(T, g, cv.k, y, x, dpatch, di);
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
        const dv = d[(y * g.w + x) * cv.channels + co];
        gb[co] += scale * dv;
        for (0..k) |ky| {
            const yy = @as(i64, @intCast(y)) + @as(i64, @intCast(ky)) - r;
            if (yy < 0 or yy >= g.h) continue;
            for (0..k) |kx| {
                const xx = @as(i64, @intCast(x)) + @as(i64, @intCast(kx)) - r;
                if (xx < 0 or xx >= g.w) continue;
                const bi = (@as(usize, @intCast(yy)) * g.w + @as(usize, @intCast(xx))) * ci_n;
                const bw = ((co * k + ky) * k + kx) * ci_n;
                for (0..ci_n) |ci| gw[bw + ci] += scale * dv * in[bi + ci];
                if (d_in) |di| for (0..ci_n) |ci| {
                    di[bi + ci] += w[bw + ci] * dv;
                };
            }
        }
    };
}

test "the fast path (gathered patches, vector dots) equals the plain loops" {
    const a = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(3);
    const r = prng.random();
    // Odd sizes; channels around and past the 16-wide vectors.
    for ([_]Grid{ .{ .h = 5, .w = 7, .c = 3 }, .{ .h = 4, .w = 4, .c = 17 }, .{ .h = 1, .w = 6, .c = 1 } }) |g| {
        for ([_]Conv{ .{ .channels = 4, .k = 3 }, .{ .channels = 2, .k = 1 }, .{ .channels = 3, .k = 5 } }) |cv| {
            const plen = cv.k * cv.k * g.c;
            const w = try a.alloc(f64, plen * cv.channels);
            defer a.free(w);
            const b = try a.alloc(f64, cv.channels);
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
            var gb1: [4]f64 = @splat(0);
            var gb2: [4]f64 = @splat(0);
            @memset(gw1, 0);
            @memset(gw2, 0);
            const di1 = try a.alloc(f64, g.size());
            defer a.free(di1);
            const di2 = try a.alloc(f64, g.size());
            defer a.free(di2);
            backward(f64, g, cv, w, in, d, 0.5, gw1, &gb1, di1);
            backwardPlain(f64, g, cv, w, in, d, 0.5, gw2, &gb2, di2);
            for (gw1, gw2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
            for (gb1, gb2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
            for (di1, di2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-12);
        }
    }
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
