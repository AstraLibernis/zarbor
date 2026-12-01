// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Challenges whose every answer an exact program computes, checked again
//! by a second program written a different way (the tests), and, where the
//! space is small enough, tested on every possible input, so a full score
//! is a proof of correctness on that domain, not a sample. Not pictures
//! and not formulas: a game, a grammar, a graph question, two algorithms.
//!
//! - tictactoe, level 0: who wins with perfect play (X, draw, O) from each
//!   of the 5,478 legal positions; level 1: a best move from each of the
//!   4,520 positions where the game goes on (any optimal move is right).
//!   Inputs: an X plane, an O plane, and whether X is to move (19). Test:
//!   every position. Oracle: minimax over all positions.
//! - brackets, level L (2..16): is a string of L brackets `(` `)`
//!   balanced? Inputs: one-hot per position (2L). Test: every one of the
//!   2^L strings. Training draws balanced and unbalanced strings equally.
//! - connect, level n (4..16): on an n x n grid of walls, is the marked
//!   start joined to the marked end through open cells (up, down, left,
//!   right)? Grid of 3 channels: wall, start, end; half the boards joined.
//!   Level 100 + n: how many separate open regions (1 to 7, or 8 or more),
//!   one channel. Oracle: a path search.
//! - parity, level n (2..18): is the number of ones in n bits odd? Test:
//!   every one of the 2^n inputs.
//! - sorting, level k (2..8): the rank of each of k numbers (k groups of k
//!   choices). Test: every one of the k! orderings, values drawn for each.
//!
//! Scores (higher is better, 1 at best): for one choice per row, the mean
//! over the true classes of the share right in each (balanced: a network
//! that always answers the common class gets 1 / classes, not the class's
//! share), `whole` the plain share right; tictactoe moves: the share of
//! positions given an optimal move; sorting: the share of items ranked
//! right, `whole` the share of lists entirely right.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const challenges = @import("challenges.zig");
const Challenge = challenges.Challenge;
const Set = challenges.Set;
const Score = challenges.Score;
const Kind = challenges.Kind;

pub fn handles(k: Kind) bool {
    return switch (k) {
        .tictactoe, .brackets, .connect, .parity, .sorting => true,
        else => false,
    };
}

pub const regions_level = 100;
/// Region counts from here on share one class ("this many or more").
pub const max_regions = 8;

pub fn validLevel(c: Challenge) bool {
    return switch (c.kind) {
        .tictactoe => c.level <= 1,
        .brackets => c.level >= 2 and c.level <= 16,
        .connect => (c.level >= 4 and c.level <= 16) or (c.level >= regions_level + 4 and c.level <= regions_level + 16),
        .parity => c.level >= 2 and c.level <= 18,
        .sorting => c.level >= 2 and c.level <= 8,
        else => unreachable,
    };
}

fn side(c: Challenge) u32 {
    return if (c.level >= regions_level) c.level - regions_level else c.level;
}

pub fn inputsOf(c: Challenge) u32 {
    return switch (c.kind) {
        .tictactoe => 19,
        .brackets => 2 * c.level,
        .connect => side(c) * side(c) * (if (c.level >= regions_level) @as(u32, 1) else 3),
        .parity => c.level,
        .sorting => c.level,
        else => unreachable,
    };
}

fn outputsOf(c: Challenge) u32 {
    return switch (c.kind) {
        .tictactoe => if (c.level == 0) 3 else 9,
        .brackets, .parity => 2,
        .connect => if (c.level >= regions_level) max_regions else 2,
        .sorting => c.level * c.level,
        else => unreachable,
    };
}

// ---- tic-tac-toe ---------------------------------------------------------------

/// A board: 9 cells, 0 empty, 1 X, 2 O, row by row.
pub const Board = [9]u2;

const lines = [8][3]u4{ .{ 0, 1, 2 }, .{ 3, 4, 5 }, .{ 6, 7, 8 }, .{ 0, 3, 6 }, .{ 1, 4, 7 }, .{ 2, 5, 8 }, .{ 0, 4, 8 }, .{ 2, 4, 6 } };

/// 1 or 2 if that player has three in a row, else 0.
pub fn winner(b: Board) u2 {
    for (lines) |l| if (b[l[0]] != 0 and b[l[0]] == b[l[1]] and b[l[1]] == b[l[2]]) return b[l[0]];
    return 0;
}

pub fn full(b: Board) bool {
    for (b) |v| if (v == 0) return false;
    return true;
}

/// X moves first, so X is to move when the counts are equal.
pub fn xToMove(b: Board) bool {
    var x: u32 = 0;
    var o: u32 = 0;
    for (b) |v| {
        x += @intFromBool(v == 1);
        o += @intFromBool(v == 2);
    }
    return x == o;
}

fn code(b: Board) u16 {
    var c: u16 = 0;
    for (b) |v| c = c * 3 + v;
    return c;
}

const n_codes = 19683; // 3^9

/// Every position reachable from the empty board (play stops at a win or
/// a full board), and each one's value with perfect play from there: +1 X
/// wins, 0 draw, -1 O wins.
pub const Tree = struct {
    positions: std.ArrayList(Board) = .empty,
    value: [n_codes]i8 = @splat(0),
    seen: [n_codes]bool = @splat(false),

    pub fn build(gpa: Allocator) !*Tree {
        const t = try gpa.create(Tree);
        errdefer gpa.destroy(t);
        t.* = .{};
        errdefer t.positions.deinit(gpa);
        _ = try t.visit(gpa, @splat(0));
        return t;
    }

    pub fn deinit(t: *Tree, gpa: Allocator) void {
        t.positions.deinit(gpa);
        gpa.destroy(t);
    }

    fn visit(t: *Tree, gpa: Allocator, b: Board) !i8 {
        const c = code(b);
        if (t.seen[c]) return t.value[c];
        t.seen[c] = true;
        try t.positions.append(gpa, b);
        const w = winner(b);
        var v: i8 = 0;
        if (w == 1) v = 1 else if (w == 2) v = -1 else if (!full(b)) {
            const x = xToMove(b);
            v = if (x) -2 else 2;
            for (0..9) |i| if (b[i] == 0) {
                var n = b;
                n[i] = if (x) 1 else 2;
                const cv = try t.visit(gpa, n);
                v = if (x) @max(v, cv) else @min(v, cv);
            };
        }
        t.value[c] = v;
        return v;
    }

    pub fn valueOf(t: *const Tree, b: Board) i8 {
        return t.value[code(b)];
    }

    /// Whether move `i` keeps the best value for the side to move.
    pub fn optimal(t: *const Tree, b: Board, i: usize) bool {
        if (b[i] != 0) return false;
        var n = b;
        const x = xToMove(b);
        n[i] = if (x) 1 else 2;
        return t.valueOf(n) == t.valueOf(b);
    }
};

pub fn encodeBoard(b: Board, out: []f32) void {
    for (b, 0..) |v, i| {
        out[i] = if (v == 1) 1 else 0;
        out[9 + i] = if (v == 2) 1 else 0;
    }
    out[18] = if (xToMove(b)) 1 else 0;
}

pub fn gameOver(b: Board) bool {
    return winner(b) != 0 or full(b);
}

// ---- brackets, parity, sorting, connect: oracles ---------------------------------

/// Bit i of `s` (low bit first) is position i: 1 an opening, 0 a closing.
pub fn balanced(s: u32, len: u32) bool {
    var depth: i32 = 0;
    for (0..len) |i| {
        depth += if ((s >> @intCast(i)) & 1 == 1) 1 else -1;
        if (depth < 0) return false;
    }
    return depth == 0;
}

pub fn odd(bits: u32) bool {
    return @popCount(bits) & 1 == 1;
}

/// Each value's rank (0 = smallest; values distinct).
pub fn ranks(values: []const f32, out: []u32) void {
    for (values, out) |v, *r| {
        var k: u32 = 0;
        for (values) |u| k += @intFromBool(u < v);
        r.* = k;
    }
}

/// Is `end` reachable from `start` through open cells (4-neighbours)?
/// `open[y * n + x]`. Breadth-first search.
pub fn joined(gpa: Allocator, open: []const bool, n: u32, start: usize, end: usize) !bool {
    const seen = try gpa.alloc(bool, open.len);
    defer gpa.free(seen);
    @memset(seen, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    try queue.append(gpa, start);
    seen[start] = true;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const c = queue.items[head];
        if (c == end) return true;
        var nb: [4]usize = undefined;
        var k: usize = 0;
        const y = c / n;
        const x = c % n;
        if (y > 0) nb[k] = c - n;
        k += @intFromBool(y > 0);
        if (y + 1 < n) nb[k] = c + n;
        k += @intFromBool(y + 1 < n);
        if (x > 0) nb[k] = c - 1;
        k += @intFromBool(x > 0);
        if (x + 1 < n) nb[k] = c + 1;
        k += @intFromBool(x + 1 < n);
        for (nb[0..k]) |d| if (open[d] and !seen[d]) {
            seen[d] = true;
            try queue.append(gpa, d);
        };
    }
    return false;
}

/// Separate regions of open cells (4-neighbours), by flood fill.
pub fn regions(gpa: Allocator, open: []const bool, n: u32) !u32 {
    const seen = try gpa.alloc(bool, open.len);
    defer gpa.free(seen);
    @memset(seen, false);
    var stack: std.ArrayList(usize) = .empty;
    defer stack.deinit(gpa);
    var count: u32 = 0;
    for (open, 0..) |o, s| {
        if (!o or seen[s]) continue;
        count += 1;
        seen[s] = true;
        try stack.append(gpa, s);
        while (stack.pop()) |c| {
            const y = c / n;
            const x = c % n;
            const cand = [4]?usize{ if (y > 0) c - n else null, if (y + 1 < n) c + n else null, if (x > 0) c - 1 else null, if (x + 1 < n) c + 1 else null };
            for (cand) |m| if (m) |d| if (open[d] and !seen[d]) {
                seen[d] = true;
                try stack.append(gpa, d);
            };
        }
    }
    return count;
}

/// Permutation `index` of 0..k-1 (factorial number system).
fn permutation(index: usize, k: u32, out: []u32) void {
    var pool: [8]u32 = undefined;
    for (0..k) |i| pool[i] = @intCast(i);
    var left: usize = k;
    var idx = index;
    var f: usize = 1;
    for (1..k) |i| f *= i;
    for (0..k) |i| {
        const pick = idx / f;
        idx %= f;
        out[i] = pool[pick];
        std.mem.copyForwards(u32, pool[pick .. left - 1], pool[pick + 1 .. left]);
        left -= 1;
        if (left > 0) f /= left;
    }
}

/// The index `permutation` maps to `order` (its inverse).
fn permutationIndex(order: []const u32) usize {
    var idx: usize = 0;
    for (order, 0..) |v, i| {
        var smaller: usize = 0;
        for (order[i + 1 ..]) |w| smaller += @intFromBool(w < v);
        idx = idx * (order.len - i) + smaller;
    }
    return idx;
}

fn factorial(k: u32) usize {
    var f: usize = 1;
    for (2..k + 1) |i| f *= i;
    return f;
}

// ---- making a set ------------------------------------------------------------------

/// The rows of a checkable challenge. Test rows: every input where the
/// space is small enough (tictactoe, brackets, parity, every ordering for
/// sorting), else `c.test_rows` drawn. Caller deinits.
pub fn make(gpa: Allocator, c_in: Challenge) !Set {
    var c = c_in;
    var prng: std.Random.DefaultPrng = .init(c.seed);
    const r = prng.random();
    const xin = inputsOf(c);
    const outs = outputsOf(c);

    var tree: ?*Tree = null;
    defer if (tree) |t| t.deinit(gpa);
    // The domain of every input, when it is tested whole.
    var domain: std.ArrayList(u32) = .empty;
    defer domain.deinit(gpa);
    switch (c.kind) {
        .tictactoe => {
            tree = try Tree.build(gpa);
            for (tree.?.positions.items, 0..) |b, i| {
                if (c.level == 1 and gameOver(b)) continue;
                try domain.append(gpa, @intCast(i));
            }
        },
        .brackets, .parity => for (0..@as(usize, 1) << @intCast(c.level)) |s| try domain.append(gpa, @intCast(s)),
        .sorting => for (0..factorial(c.level)) |p| try domain.append(gpa, @intCast(p)),
        .connect => {},
        else => unreachable,
    }
    if (domain.items.len > 0) c.test_rows = domain.items.len;

    const x = try gpa.alloc(f32, c.rows * xin);
    errdefer gpa.free(x);
    const y = try gpa.alloc(f32, c.rows * outs);
    errdefer gpa.free(y);
    const tx = try gpa.alloc(f32, c.test_rows * xin);
    errdefer gpa.free(tx);
    const ty = try gpa.alloc(f32, c.test_rows * outs);
    errdefer gpa.free(ty);
    const n_groups: usize = if (c.kind == .sorting) c.level else 1;
    const groups = try gpa.alloc(spec_mod.Group, n_groups);
    errdefer gpa.free(groups);
    const glen: u32 = outs / @as(u32, @intCast(n_groups));
    for (groups, 0..) |*g, i| g.* = .{ .start = @as(u32, @intCast(i)) * glen, .len = glen };
    @memset(y, 0);
    @memset(ty, 0);

    // The inputs training drew (domain values; for sorting, the ordering's
    // index), so the test can be split into seen and unseen inputs.
    var drawn: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer drawn.deinit(gpa);

    const scratch_n = side(c) * side(c);
    const open = try gpa.alloc(bool, @max(scratch_n, 1));
    defer gpa.free(open);

    for ([_]bool{ false, true }) |is_test| {
        const n_rows: usize = if (is_test) c.test_rows else c.rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        for (0..n_rows) |row| {
            const xr = xs[row * xin ..][0..xin];
            const yr = ys[row * outs ..][0..outs];
            // Training rows draw from the domain; test rows walk all of it.
            const pick: u32 = if (domain.items.len == 0) 0 else if (is_test) domain.items[row] else blk: {
                if (c.kind == .brackets) {
                    // Half balanced, half not (balanced strings are rare).
                    const want = row % 2 == 0;
                    while (true) {
                        const s = domain.items[r.uintLessThan(usize, domain.items.len)];
                        if (balanced(s, c.level) == want) break :blk s;
                    }
                }
                break :blk domain.items[r.uintLessThan(usize, domain.items.len)];
            };
            switch (c.kind) {
                .tictactoe => {
                    const b = tree.?.positions.items[pick];
                    encodeBoard(b, xr);
                    if (c.level == 0) {
                        const v = tree.?.valueOf(b);
                        yr[@intCast(1 - v)] = 1; // X wins, draw, O wins
                    } else {
                        var k: f32 = 0;
                        for (0..9) |i| k += @floatFromInt(@intFromBool(tree.?.optimal(b, i)));
                        for (0..9) |i| yr[i] = if (tree.?.optimal(b, i)) 1 / k else 0;
                    }
                },
                .brackets => {
                    for (0..c.level) |i| {
                        const open_b = (pick >> @intCast(i)) & 1 == 1;
                        xr[2 * i] = if (open_b) 1 else 0;
                        xr[2 * i + 1] = if (open_b) 0 else 1;
                    }
                    yr[@intFromBool(balanced(pick, c.level))] = 1;
                },
                .parity => {
                    for (0..c.level) |i| xr[i] = @floatFromInt((pick >> @intCast(i)) & 1);
                    yr[@intFromBool(odd(pick))] = 1;
                },
                .sorting => {
                    const k = c.level;
                    var order: [8]u32 = undefined;
                    if (is_test) permutation(pick, k, order[0..k]) else {
                        for (0..k) |i| order[i] = @intCast(i);
                        r.shuffle(u32, order[0..k]);
                        try drawn.put(gpa, @intCast(permutationIndex(order[0..k])), {});
                    }
                    // Distinct values in increasing order, placed so item i
                    // has rank order[i].
                    var vals: [8]f32 = undefined;
                    var acc: f32 = 0;
                    for (0..k) |i| {
                        acc += 0.05 + r.float(f32);
                        vals[i] = acc;
                    }
                    for (0..k) |i| xr[i] = vals[order[i]] / acc;
                    for (0..k) |i| yr[i * k + order[i]] = 1;
                },
                .connect => try fillConnect(gpa, c, r, open, row, xr, yr),
                else => unreachable,
            }
            if (!is_test and domain.items.len > 0 and c.kind != .sorting) try drawn.put(gpa, pick, {});
        }
    }
    // Which test inputs training also drew (connect draws fresh boards: none known).
    const seen: []bool = if (domain.items.len == 0) &.{} else try gpa.alloc(bool, c.test_rows);
    errdefer gpa.free(seen);
    for (seen, domain.items) |*sn, d| sn.* = drawn.contains(d);
    var s: Set = .{ .challenge = c, .inputs = xin, .x = x, .y = y, .tx = tx, .ty = ty, .outputs = outs, .groups = groups, .seen = seen };
    if (c.kind == .connect) s.grid = .{ .h = side(c), .w = side(c), .c = if (c.level >= regions_level) 1 else 3 };
    return s;
}

fn fillConnect(gpa: Allocator, c: Challenge, r: std.Random, open: []bool, row: usize, xr: []f32, yr: []f32) !void {
    const n = side(c);
    const cells = n * n;
    if (c.level >= regions_level) {
        const density = 0.3 + 0.35 * r.float(f32);
        for (open) |*o| o.* = r.float(f32) >= density;
        for (open, 0..) |o, i| xr[i] = if (o) 0 else 1;
        const count = try regions(gpa, open, n);
        yr[@min(count, max_regions) -| 1] = 1;
        return;
    }
    // Joined or not, alternating, so half the boards are each.
    const want = row % 2 == 0;
    while (true) {
        const density = 0.3 + 0.3 * r.float(f32);
        for (open) |*o| o.* = r.float(f32) >= density;
        const start = r.uintLessThan(usize, cells);
        const end = r.uintLessThan(usize, cells);
        if (start == end) continue;
        open[start] = true;
        open[end] = true;
        if (try joined(gpa, open, n, start, end) != want) continue;
        for (0..cells) |i| {
            xr[3 * i] = if (open[i]) 0 else 1;
            xr[3 * i + 1] = if (i == start) 1 else 0;
            xr[3 * i + 2] = if (i == end) 1 else 0;
        }
        yr[@intFromBool(want)] = 1;
        return;
    }
}

// ---- scoring -----------------------------------------------------------------------

/// The score of predictions `out` (test rows x outputs) on a checkable set:
/// on every test row, and (where the set knows which inputs training drew)
/// again on the inputs training never saw.
pub fn score(s: *const Set, out: []const f32) Score {
    var res = scoreRows(s, out, null);
    if (s.seen.len > 0) {
        var unseen: usize = 0;
        for (s.seen) |sn| unseen += @intFromBool(!sn);
        res.unseen_rows = unseen;
        if (unseen > 0) {
            const u = scoreRows(s, out, s.seen);
            res.unseen = u.value;
            res.unseen_whole = u.whole;
        }
    }
    return res;
}

/// The score over the test rows, leaving out those `skip` marks.
fn scoreRows(s: *const Set, out: []const f32, skip: ?[]const bool) Score {
    const c = s.challenge;
    const outs = s.outputs;
    var res: Score = .{ .value = 0 };
    var kept: usize = 0;
    for (0..c.test_rows) |i| kept += @intFromBool(skip == null or !skip.?[i]);
    const n_rows: f64 = @floatFromInt(@max(kept, 1));
    if (c.kind == .tictactoe and c.level == 1) {
        var right: usize = 0;
        for (0..c.test_rows) |i| {
            if (skip) |sk| if (sk[i]) continue;
            const o = out[i * outs ..][0..outs];
            right += @intFromBool(s.ty[i * outs + std.mem.findMax(f32, o)] > 0);
        }
        res.value = @as(f64, @floatFromInt(right)) / n_rows;
        res.whole = res.value;
        return res;
    }
    if (c.kind == .sorting) {
        const k = c.level;
        var items: usize = 0;
        var lists: usize = 0;
        for (0..c.test_rows) |i| {
            if (skip) |sk| if (sk[i]) continue;
            var all = true;
            for (0..k) |g| {
                const o = out[i * outs + g * k ..][0..k];
                const t = s.ty[i * outs + g * k ..][0..k];
                const ok = t[std.mem.findMax(f32, o)] > 0;
                items += @intFromBool(ok);
                all = all and ok;
            }
            lists += @intFromBool(all);
        }
        res.value = @as(f64, @floatFromInt(items)) / (n_rows * @as(f64, @floatFromInt(k)));
        res.whole = @as(f64, @floatFromInt(lists)) / n_rows;
        return res;
    }
    // One choice per row: balanced over the true classes.
    var per_right: [max_regions]usize = @splat(0);
    var per_n: [max_regions]usize = @splat(0);
    var right: usize = 0;
    for (0..c.test_rows) |i| {
        if (skip) |sk| if (sk[i]) continue;
        const o = out[i * outs ..][0..outs];
        const t = s.ty[i * outs ..][0..outs];
        const truth = std.mem.findMax(f32, t);
        const ok = std.mem.findMax(f32, o) == truth;
        per_n[truth] += 1;
        per_right[truth] += @intFromBool(ok);
        right += @intFromBool(ok);
    }
    var sum: f64 = 0;
    var classes: usize = 0;
    for (per_right[0..outs], per_n[0..outs]) |pr, pn| if (pn > 0) {
        sum += @as(f64, @floatFromInt(pr)) / @as(f64, @floatFromInt(pn));
        classes += 1;
    };
    res.value = sum / @as(f64, @floatFromInt(@max(classes, 1)));
    res.whole = @as(f64, @floatFromInt(right)) / n_rows;
    return res;
}

// ---- tests: every oracle against a second one, written differently ---------------

/// Plain minimax, no memory, no shared code with `Tree`.
fn negamax(b: Board, x_to_move: bool) i8 {
    const w = winner(b);
    if (w != 0) return if (w == 1) 1 else -1;
    if (full(b)) return 0;
    var best: i8 = if (x_to_move) -2 else 2;
    for (0..9) |i| if (b[i] == 0) {
        var n = b;
        n[i] = if (x_to_move) 1 else 2;
        const v = negamax(n, !x_to_move);
        best = if (x_to_move) @max(best, v) else @min(best, v);
    };
    return best;
}

test "tic-tac-toe: the known counts, and minimax agrees with plain search on every position" {
    const a = std.testing.allocator;
    const t = try Tree.build(a);
    defer t.deinit(a);
    // 5,478 legal positions; 958 finished: 626 won by X, 316 by O, 16 drawn.
    try std.testing.expectEqual(5478, t.positions.items.len);
    var done: usize = 0;
    var xw: usize = 0;
    var ow: usize = 0;
    var dr: usize = 0;
    for (t.positions.items) |b| {
        if (!gameOver(b)) continue;
        done += 1;
        switch (winner(b)) {
            1 => xw += 1,
            2 => ow += 1,
            else => dr += 1,
        }
    }
    try std.testing.expectEqual(958, done);
    try std.testing.expectEqual(626, xw);
    try std.testing.expectEqual(316, ow);
    try std.testing.expectEqual(16, dr);
    // The empty board is a draw with perfect play.
    try std.testing.expectEqual(0, t.valueOf(@splat(0)));
    for (t.positions.items) |b| try std.testing.expectEqual(negamax(b, xToMove(b)), t.valueOf(b));
}

test "brackets: the counter agrees with a stack, and balanced strings are Catalan numbers" {
    const catalan = [_]usize{ 1, 1, 2, 5, 14, 42, 132, 429, 1430 };
    for (1..17) |len| {
        var count: usize = 0;
        for (0..@as(usize, 1) << @intCast(len)) |s| {
            // A stack of opens: push on 1, pop on 0, fail on pop of empty.
            var stack: usize = 0;
            var ok = true;
            for (0..len) |i| {
                if ((s >> @intCast(i)) & 1 == 1) stack += 1 else if (stack == 0) {
                    ok = false;
                    break;
                } else stack -= 1;
            }
            ok = ok and stack == 0;
            try std.testing.expectEqual(ok, balanced(@intCast(s), @intCast(len)));
            count += @intFromBool(ok);
        }
        try std.testing.expectEqual(if (len % 2 == 0) catalan[len / 2] else 0, count);
    }
}

test "parity: popcount agrees with folding by xor" {
    for (0..1 << 16) |s| {
        var f: u32 = 0;
        var v: u32 = @intCast(s);
        while (v != 0) : (v >>= 1) f ^= v & 1;
        try std.testing.expectEqual(f == 1, odd(@intCast(s)));
    }
}

test "sorting: ranks agree with a sort, and every ordering appears once" {
    var prng: std.Random.DefaultPrng = .init(4);
    const r = prng.random();
    for (0..500) |_| {
        var v: [6]f32 = undefined;
        for (&v) |*x| x.* = r.float(f32);
        var rk: [6]u32 = undefined;
        ranks(&v, &rk);
        var idx = [_]u32{ 0, 1, 2, 3, 4, 5 };
        std.mem.sort(u32, &idx, &v, struct {
            fn lt(vals: *const [6]f32, p: u32, q: u32) bool {
                return vals[p] < vals[q];
            }
        }.lt);
        for (idx, 0..) |item, pos| try std.testing.expectEqual(@as(u32, @intCast(pos)), rk[item]);
    }
    // Every permutation of 5 once.
    var seen: [5 * 5 * 5 * 5 * 5]bool = @splat(false);
    for (0..factorial(5)) |p| {
        var o: [5]u32 = undefined;
        permutation(p, 5, &o);
        var used: [5]bool = @splat(false);
        var key: usize = 0;
        for (o) |q| {
            try std.testing.expect(!used[q]);
            used[q] = true;
            key = key * 5 + q;
        }
        try std.testing.expect(!seen[key]);
        seen[key] = true;
    }
}

/// Union-find over open cells: the second answer to "joined" and "regions".
const UnionFind = struct {
    parent: []usize,
    fn find(u: UnionFind, i: usize) usize {
        var k = i;
        while (u.parent[k] != k) k = u.parent[k];
        return k;
    }
    fn join(u: UnionFind, i: usize, j: usize) void {
        u.parent[u.find(i)] = u.find(j);
    }
};

test "connect: the path search and flood fill agree with union-find" {
    const a = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(6);
    const r = prng.random();
    for ([_]u32{ 4, 7, 12 }) |n| for (0..200) |_| {
        const cells = n * n;
        const open = try a.alloc(bool, cells);
        defer a.free(open);
        for (open) |*o| o.* = r.float(f32) > 0.45;
        const parent = try a.alloc(usize, cells);
        defer a.free(parent);
        for (parent, 0..) |*p, i| p.* = i;
        const uf: UnionFind = .{ .parent = parent };
        for (0..cells) |i| if (open[i]) {
            if (i % n + 1 < n and open[i + 1]) uf.join(i, i + 1);
            if (i + n < cells and open[i + n]) uf.join(i, i + n);
        };
        var roots: usize = 0;
        for (0..cells) |i| roots += @intFromBool(open[i] and uf.find(i) == i);
        try std.testing.expectEqual(roots, try regions(a, open, n));
        for (0..20) |_| {
            const s = r.uintLessThan(usize, cells);
            const e = r.uintLessThan(usize, cells);
            if (!open[s] or !open[e]) continue;
            try std.testing.expectEqual(uf.find(s) == uf.find(e), try joined(a, open, n, s, e));
        }
    };
}

test "checkable sets: every input once in the test rows, targets match the oracles" {
    const a = std.testing.allocator;
    // Parity 10: the test rows are all 1,024 inputs, each once.
    var p = try make(a, .{ .kind = .parity, .level = 10, .rows = 50, .test_rows = 1 });
    defer p.deinit(a);
    try std.testing.expectEqual(1024, p.challenge.test_rows);
    var seen: [1024]bool = @splat(false);
    for (0..1024) |i| {
        var v: usize = 0;
        for (0..10) |b| v |= @as(usize, @intFromBool(p.tx[i * 10 + b] > 0.5)) << @intCast(b);
        try std.testing.expect(!seen[v]);
        seen[v] = true;
        try std.testing.expectEqual(@as(f32, if (odd(@intCast(v))) 1 else 0), p.ty[i * 2 + 1]);
    }
    // Tic-tac-toe moves: every position that goes on, each target an
    // optimal move distribution summing to 1.
    var m = try make(a, .{ .kind = .tictactoe, .level = 1, .rows = 10, .test_rows = 1 });
    defer m.deinit(a);
    try std.testing.expectEqual(4520, m.challenge.test_rows);
    for (0..m.challenge.test_rows) |i| {
        var sum: f32 = 0;
        for (m.ty[i * 9 ..][0..9]) |v| sum += v;
        try std.testing.expectApproxEqAbs(1, sum, 1e-5);
    }
    // Brackets: training rows half balanced.
    var b = try make(a, .{ .kind = .brackets, .level = 8, .rows = 100, .test_rows = 1 });
    defer b.deinit(a);
    var bal: usize = 0;
    for (0..100) |i| bal += @intFromBool(b.y[i * 2 + 1] > 0.5);
    try std.testing.expectEqual(50, bal);
    try std.testing.expectEqual(256, b.challenge.test_rows);
    // A perfect predictor scores 1; always "unbalanced" scores 0.5.
    try std.testing.expectEqual(1, score(&b, b.ty).value);
    const always = try a.alloc(f32, b.ty.len);
    defer a.free(always);
    for (0..256) |i| {
        always[i * 2] = 1;
        always[i * 2 + 1] = 0;
    }
    try std.testing.expectEqual(0.5, score(&b, always).value);
    // Connect: half the boards joined, and each target agrees with a search.
    var cn = try make(a, .{ .kind = .connect, .level = 6, .rows = 40, .test_rows = 40 });
    defer cn.deinit(a);
    var joined_n: usize = 0;
    for (0..40) |i| {
        const xr = cn.tx[i * 108 ..][0..108];
        var open: [36]bool = undefined;
        var s: usize = 0;
        var e: usize = 0;
        for (0..36) |k| {
            open[k] = xr[3 * k] == 0;
            if (xr[3 * k + 1] == 1) s = k;
            if (xr[3 * k + 2] == 1) e = k;
        }
        const j = try joined(a, &open, 6, s, e);
        try std.testing.expectEqual(@as(f32, if (j) 1 else 0), cn.ty[i * 2 + 1]);
        joined_n += @intFromBool(j);
    }
    try std.testing.expectEqual(20, joined_n);
    // Sorting 4: every ordering, and the targets are the ranks.
    var so = try make(a, .{ .kind = .sorting, .level = 4, .rows = 10, .test_rows = 1 });
    defer so.deinit(a);
    try std.testing.expectEqual(24, so.challenge.test_rows);
    for (0..24) |i| {
        var rk: [4]u32 = undefined;
        ranks(so.tx[i * 4 ..][0..4], &rk);
        for (0..4) |g| try std.testing.expectEqual(1, so.ty[i * 16 + g * 4 + rk[g]]);
    }
}

test "permutationIndex inverts permutation" {
    var order: [5]u32 = undefined;
    for (0..factorial(5)) |p| {
        permutation(p, 5, &order);
        try std.testing.expectEqual(p, permutationIndex(&order));
    }
}

test "a test input is marked seen exactly when the training rows hold it" {
    const a = std.testing.allocator;
    for ([_]Challenge{
        .{ .kind = .brackets, .level = 8, .rows = 300 },
        .{ .kind = .parity, .level = 8, .rows = 100 },
        .{ .kind = .tictactoe, .level = 0, .rows = 2000 },
    }) |c| {
        var s = try make(a, c);
        defer s.deinit(a);
        try std.testing.expectEqual(s.challenge.test_rows, s.seen.len);
        var some_seen = false;
        var some_unseen = false;
        for (0..s.challenge.test_rows) |i| {
            const t = s.tx[i * s.inputs ..][0..s.inputs];
            var found = false;
            for (0..s.challenge.rows) |j| {
                if (std.mem.eql(f32, t, s.x[j * s.inputs ..][0..s.inputs])) {
                    found = true;
                    break;
                }
            }
            try std.testing.expectEqual(found, s.seen[i]);
            some_seen = some_seen or found;
            some_unseen = some_unseen or !found;
        }
        try std.testing.expect(some_seen and some_unseen);
    }
}
