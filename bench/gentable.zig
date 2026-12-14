// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A seeded synthetic table for timing real training jobs (decision D3, docs/PLAN.md section 8,
//! LATER-D3 P1): the 500k-row bench table, made again on any machine instead of copied.
//!
//! Shape: 10 numeric columns (uniform, normal, skewed, a few missing), 3 text columns of 5, 40 and
//! 200 values (under the trees' 255-level default), a two-class label `y` from a non-linear rule
//! of six of them plus noise. The same seed gives the same bytes (500k rows, seed 42: sha256
//! 7cff520a650dd58b6f15fe896482a9132586acaa49f8a2e6be2ff030bc5ccae2).
//!
//! Run: zig build bench-gentable -Doptimize=ReleaseFast -- [rows] [seed] > table.csv

const std = @import("std");

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const args = try init.minimal.args.toSlice(gpa);
    const rows: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 500_000;
    const seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 42;

    var buf: [1 << 16]u8 = undefined;
    var fw = std.Io.File.stdout().writerStreaming(init.io, &buf);
    const w = &fw.interface;

    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();

    try w.writeAll("id,u0,u1,u2,n0,n1,n2,s0,s1,m0,m1,c5,c40,c200,y\n");
    for (0..rows) |i| {
        var x: [10]f64 = undefined;
        for (x[0..3]) |*v| v.* = r.float(f64);
        for (x[3..6]) |*v| v.* = r.floatNorm(f64);
        for (x[6..8]) |*v| v.* = r.floatExp(f64);
        for (x[8..10]) |*v| v.* = r.float(f64) * 100;
        const c5 = r.uintLessThan(u32, 5);
        const c40 = r.uintLessThan(u32, 40);
        // Few values carry most rows, as text columns do.
        const c200: u32 = @trunc(@min(199, 200 * std.math.pow(f64, r.float(f64), 3)));

        const z = 2.0 * (x[0] - 0.5) * (x[3] + 0.3) + @sin(4 * x[1]) + 0.8 * std.math.log1p(x[6]) -
            0.03 * (x[8] - 50) * (if (c5 == 2) @as(f64, 1) else -0.5) +
            (if (c40 % 7 == 0) @as(f64, 0.9) else 0) - 0.006 * @as(f64, @floatFromInt(c200)) +
            1.2 * r.floatNorm(f64);
        const y: u8 = if (z > 0) 1 else 0;

        try w.print("{d}", .{i});
        for (x, 0..) |v, k| {
            // About 3% missing in m0 and m1.
            if (k >= 8 and r.float(f64) < 0.03) {
                try w.writeAll(",");
            } else {
                try w.print(",{d:.4}", .{v});
            }
        }
        try w.print(",k{d},g{d},t{d},{d}\n", .{ c5, c40, c200, y });
    }
    try w.flush();
}
