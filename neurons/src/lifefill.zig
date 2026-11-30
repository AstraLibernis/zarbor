// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! How much does a starting shape fill? (docs/PLAN.md G1.) A shape is any
//! pattern of live cells in a 5 x 5 box (2^25 of them, bit y·5 + x), set
//! in the middle of an empty 64 x 64 board; Life runs for a fixed number
//! of steps with everything past the edge dead; the fill is the number of
//! live cells at the end.
//!
//! The step is bit-parallel: a row is one u64, and the eight neighbours of
//! all 64 cells are counted at once with a few adders of bits, so every
//! shape can be run (`fillAll`: the exact answer a search is judged by).
//! Checked cell for cell against `challenges.lifeStep`.

const std = @import("std");
const Pool = @import("cpu.zig").Pool;

pub const side = 64;
pub const box = 5;
pub const shape_count: u32 = 1 << (box * box);
/// The box's top-left cell on the board.
pub const origin = (side - box) / 2;

pub const Board = [side]u64;

/// The board with `shape` in its middle (column x of a row is bit x).
pub fn place(shape: u32) Board {
    var b: Board = @splat(0);
    for (0..box) |y| {
        const row: u64 = (shape >> @intCast(y * box)) & 0x1f;
        b[origin + y] = row << origin;
    }
    return b;
}

/// One generation: `out` from `b` (dead past every edge).
pub fn step(b: *const Board, out: *Board) void {
    for (0..side) |y| {
        const up: u64 = if (y > 0) b[y - 1] else 0;
        const cur = b[y];
        const down: u64 = if (y + 1 < side) b[y + 1] else 0;
        // Three cells above and three below, as a 2-bit count per column.
        const ul = up << 1;
        const ur = up >> 1;
        const up_low = ul ^ up ^ ur;
        const u_carry = (ul & up) | (ul & ur) | (up & ur);
        const dl = down << 1;
        const dr = down >> 1;
        const down_low = dl ^ down ^ dr;
        const d_carry = (dl & down) | (dl & dr) | (down & dr);
        // Left and right in the cell's own row.
        const cl = cur << 1;
        const cr = cur >> 1;
        const cur_low = cl ^ cr;
        const c_carry = cl & cr;
        // Add the three counts: ones, twos, fours, eights of the neighbour count.
        const ones = up_low ^ down_low ^ cur_low;
        const k1 = (up_low & down_low) | (up_low & cur_low) | (down_low & cur_low);
        const p = u_carry ^ d_carry;
        const q = u_carry & d_carry;
        const r = c_carry ^ k1;
        const s = c_carry & k1;
        const twos = p ^ r;
        const t = p & r;
        const fours = q ^ s ^ t;
        const eights = (q & s) | (q & t) | (s & t);
        // Alive next: exactly 3 neighbours, or 2 and alive now.
        out[y] = twos & ~fours & ~eights & (ones | cur);
    }
}

pub fn count(b: *const Board) u32 {
    var n: u32 = 0;
    for (b) |row| n += @popCount(row);
    return n;
}

/// The live cells `steps` generations after `shape` is placed.
pub fn fill(shape: u32, steps: u32) u16 {
    var a = place(shape);
    var b: Board = undefined;
    var cur: *Board = &a;
    var next: *Board = &b;
    for (0..steps) |_| {
        step(cur, next);
        // A board that no longer changes (dead, or all still lifes) is done.
        if (std.mem.eql(u64, cur, next)) break;
        std.mem.swap(*Board, &cur, &next);
    }
    return @intCast(count(cur));
}

/// The fill of every shape: `out[shape]`, on the pool's threads.
pub fn fillAll(pool: *Pool, steps: u32, out: []u16) void {
    std.debug.assert(out.len == shape_count);
    const Ctx = struct {
        out: []u16,
        steps: u32,
        fn work(ctx: *anyopaque, _: usize, start: usize, end: usize) void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            for (start..end) |shape| c.out[shape] = fill(@intCast(shape), c.steps);
        }
    };
    var ctx: Ctx = .{ .out = out, .steps = steps };
    pool.parallelFor(shape_count, &ctx, Ctx.work, 4096);
}

/// The shape moved to its box's top-left corner.
fn corner(shape: u32) u32 {
    if (shape == 0) return 0;
    var s = shape;
    while (s & 0x1f == 0) s >>= box; // empty top rows
    const left_col: u32 = 0x108421; // bit 0 of every row
    while (s & left_col == 0) s >>= 1; // empty left columns
    return s;
}

/// One name for a shape and all its turns, mirror images and shifts inside
/// the box: the smallest of them. Shapes with the same name are the same
/// pattern.
pub fn canonical(shape: u32) u32 {
    var best: u32 = std.math.maxInt(u32);
    var s = shape;
    for (0..2) |_| {
        for (0..4) |_| {
            best = @min(best, corner(s));
            // A quarter turn: (y, x) -> (x, 4 - y).
            var turned: u32 = 0;
            for (0..box) |y| for (0..box) |x| {
                if ((s >> @intCast(y * box + x)) & 1 == 1) turned |= @as(u32, 1) << @intCast(x * box + (box - 1 - y));
            };
            s = turned;
        }
        // The mirror image: (y, x) -> (y, 4 - x).
        var flipped: u32 = 0;
        for (0..box) |y| for (0..box) |x| {
            if ((s >> @intCast(y * box + x)) & 1 == 1) flipped |= @as(u32, 1) << @intCast(y * box + (box - 1 - x));
        };
        s = flipped;
    }
    return best;
}

/// A shape from rows of text ('#' alive), top row first.
pub fn parse(comptime rows: []const []const u8) u32 {
    var s: u32 = 0;
    for (rows, 0..) |row, y| for (row, 0..) |c, x| {
        if (c == '#') s |= @as(u32, 1) << @intCast(y * box + x);
    };
    return s;
}

test "the bit-parallel step equals lifeStep cell for cell" {
    const challenges = @import("challenges.zig");
    const a = std.testing.allocator;
    const board = try a.alloc(f32, side * side);
    defer a.free(board);
    const target = try a.alloc(f32, 2 * side * side);
    defer a.free(target);
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    for (0..12) |trial| {
        // Random 5x5 shapes, and (every third) a full random board, which
        // reaches the edges at once.
        var b: Board = if (trial % 3 == 2) undefined else place(r.int(u32) & (shape_count - 1));
        if (trial % 3 == 2) for (&b) |*row| {
            row.* = r.int(u64) & r.int(u64);
        };
        for (0..25) |_| {
            for (0..side) |y| for (0..side) |x| {
                board[y * side + x] = @floatFromInt((b[y] >> @intCast(x)) & 1);
            };
            challenges.lifeStep(side, board, target);
            var next: Board = undefined;
            step(&b, &next);
            for (0..side) |y| for (0..side) |x| {
                const want = target[2 * (y * side + x) + 1] > 0.5;
                try std.testing.expectEqual(want, (next[y] >> @intCast(x)) & 1 == 1);
            };
            b = next;
        }
    }
}

test "known patterns: nothing, a lone cell, block, blinker, glider; one name for every turn of a shape" {
    try std.testing.expectEqual(0, fill(0, 100));
    try std.testing.expectEqual(0, fill(1, 100));
    const block = parse(&.{ "##", "##" });
    const blinker = parse(&.{"###"});
    const glider = parse(&.{ ".#.", "..#", "###" });
    try std.testing.expectEqual(4, fill(block, 100));
    try std.testing.expectEqual(3, fill(blinker, 100));
    try std.testing.expectEqual(3, fill(blinker, 101));
    // Still 5 cells and still moving after 100 steps (25 cells from the middle).
    try std.testing.expectEqual(5, fill(glider, 100));
    // The same shape turned, mirrored and shifted has one name.
    const turned = parse(&.{ "..#", "#.#", ".##" });
    const shifted = parse(&.{ ".....", "..#..", "...#.", ".###." });
    try std.testing.expectEqual(canonical(glider), canonical(turned));
    try std.testing.expectEqual(canonical(glider), canonical(shifted));
    try std.testing.expect(canonical(glider) != canonical(blinker));
    // The R-pentomino outgrows the other four-neighbour pentominoes by far.
    const r_pent = parse(&.{ ".##", "##.", ".#." });
    try std.testing.expect(fill(r_pent, 100) > 50);
}
