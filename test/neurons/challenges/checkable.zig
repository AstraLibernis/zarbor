// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/challenges/checkable.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const factorial = @import("zneuro").checkable.factorial;
const Tree = @import("zneuro").checkable.Tree;
const Challenge = @import("zneuro").challenges.Challenge;
const Board = @import("zneuro").checkable.Board;
const full = @import("zneuro").checkable.full;
const winner = @import("zneuro").checkable.winner;
const xToMove = @import("zneuro").checkable.xToMove;
const gameOver = @import("zneuro").checkable.gameOver;
const balanced = @import("zneuro").checkable.balanced;
const odd = @import("zneuro").checkable.odd;
const ranks = @import("zneuro").checkable.ranks;
const joined = @import("zneuro").checkable.joined;
const regions = @import("zneuro").checkable.regions;
const permutation = @import("zneuro").checkable.permutation;
const permutationIndex = @import("zneuro").checkable.permutationIndex;
const make = @import("zneuro").checkable.make;
const score = @import("zneuro").checkable.score;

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
