// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/challenges/challenges.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const random_rule_count = @import("zneuro").challenges.random_rule_count;
const spec_mod = @import("zneuro").spec;
const Outcome = @import("zneuro").challenges.Outcome;
const summarize = @import("zneuro").challenges.summarize;
const firstOptionShare = @import("zneuro").challenges.firstOptionShare;
const Set = @import("zneuro").challenges.Set;
const randomRule = @import("zneuro").challenges.randomRule;
const rules = @import("zneuro").challenges.rules;
const ruleStep = @import("zneuro").challenges.ruleStep;
const make = @import("zneuro").challenges.make;
const makeMaze = @import("zneuro").challenges.makeMaze;
const lifeStep = @import("zneuro").challenges.lifeStep;

test "summarize: mean, sample deviation and whole over the runs that finished; the first-option share of a set" {
    const outs = [_]Outcome{
        .{ .score = .{ .value = 0.8, .whole = 0.5 }, .secs = 1, .ok = true },
        .{ .score = .{ .value = 0.3 }, .ok = false }, // failed: left out
        .{ .score = .{ .value = 0.9, .whole = 0.7 }, .secs = 3, .ok = true },
        .{ .score = .{ .value = 1.0, .whole = 0.9 }, .secs = 2, .ok = true },
    };
    const s = summarize(&outs);
    try std.testing.expectEqual(3, s.ok);
    try std.testing.expectApproxEqAbs(0.9, s.mean, 1e-12);
    try std.testing.expectApproxEqAbs(0.1, s.sd, 1e-12); // sqrt((0.01 + 0 + 0.01) / 2)
    try std.testing.expectApproxEqAbs(0.7, s.whole, 1e-12);
    try std.testing.expectApproxEqAbs(2, s.secs, 1e-12);
    try std.testing.expect(std.math.isNan(summarize(outs[1..2]).mean));
    // Two test rows, two groups that start past the outputs' start: 3 of the
    // 4 answers are the first option.
    const groups = [_]spec_mod.Group{ .{ .start = 2, .len = 2 }, .{ .start = 4, .len = 2 } };
    var ty = [_]f32{ 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1 };
    var none: [0]f32 = .{};
    const set: Set = .{ .challenge = .{ .kind = .volume, .level = 0, .rows = 1, .test_rows = 2 }, .inputs = 1, .x = &none, .y = &none, .tx = &none, .ty = &ty, .outputs = 6, .groups = @constCast(&groups) };
    try std.testing.expectApproxEqAbs(0.75, firstOptionShare(&set), 1e-12);
}

test "a maze is perfect: every cell open, exactly cells - 1 passages, all connected" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 4, 9 }) |g| {
        const w = try makeMaze(a, g, 3);
        defer a.free(w);
        const px = 2 * g + 1;
        var open: usize = 0;
        for (w) |v| open += @intFromBool(!v);
        // g² cells and g² - 1 knocked-down walls between them.
        try std.testing.expectEqual(2 * g * g - 1, open);
        // The border is wall.
        for (0..px) |i| {
            try std.testing.expect(w[i] and w[(px - 1) * px + i] and w[i * px] and w[i * px + px - 1]);
        }
        // Flood fill from the first cell reaches every open pixel.
        const seen = try a.alloc(bool, px * px);
        defer a.free(seen);
        @memset(seen, false);
        var stack: std.ArrayList(usize) = .empty;
        defer stack.deinit(a);
        try stack.append(a, px + 1);
        seen[px + 1] = true;
        var reached: usize = 1;
        while (stack.pop()) |p| {
            for ([_]usize{ p - 1, p + 1, p - px, p + px }) |q| {
                if (!w[q] and !seen[q]) {
                    seen[q] = true;
                    reached += 1;
                    try stack.append(a, q);
                }
            }
        }
        try std.testing.expectEqual(open, reached);
    }
}

test "life: a blinker turns, a block stays, edges are dead" {
    // 5x5: a horizontal blinker in the middle row turns vertical.
    var b: [25]f32 = @splat(0);
    b[2 * 5 + 1] = 1;
    b[2 * 5 + 2] = 1;
    b[2 * 5 + 3] = 1;
    var t: [50]f32 = undefined;
    lifeStep(5, &b, &t);
    for (0..25) |i| {
        const want_alive = i == 1 * 5 + 2 or i == 2 * 5 + 2 or i == 3 * 5 + 2;
        try std.testing.expectEqual(@as(f32, if (want_alive) 1 else 0), t[2 * i + 1]);
        try std.testing.expectEqual(1 - t[2 * i + 1], t[2 * i]);
    }
    // A 2x2 block in a corner stays (the edge counts as dead, not wrapped).
    var c: [9]f32 = .{ 1, 1, 0, 1, 1, 0, 0, 0, 0 };
    var u: [18]f32 = undefined;
    lifeStep(3, &c, &u);
    for (0..9) |i| try std.testing.expectEqual(c[i], u[2 * i + 1]);
    // The set: a grid, one group per cell.
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .life, .level = 6, .rows = 50, .test_rows = 10 });
    defer s.deinit(a);
    try std.testing.expectEqual(36, s.groups.len);
    try std.testing.expectEqual(72, s.outputs);
    try std.testing.expectEqual(spec_mod.Grid{ .h = 6, .w = 6, .c = 1 }, s.grid.?);
}

test "rules: square equals Life, wind follows rule 110 from the row above, plus ignores diagonals" {
    var prng: std.Random.DefaultPrng = .init(4);
    const r = prng.random();
    var b: [100]f32 = undefined;
    var t1: [200]f32 = undefined;
    var t2: [200]f32 = undefined;
    for (0..20) |_| {
        for (&b) |*v| v.* = if (r.float(f32) < 0.4) 1 else 0;
        ruleStep(rules[0], 10, &b, &t1);
        lifeStep(10, &b, &t2);
        try std.testing.expectEqualSlices(f32, &t2, &t1);
    }
    // Wind: a single live cell above makes the pattern 010 below it (rule
    // 110: on), 001 to its left (on) and 100 to its right (off).
    @memset(&b, 0);
    b[0 * 10 + 5] = 1;
    ruleStep(rules[4], 10, &b, &t1);
    try std.testing.expectEqual(1, t1[2 * (1 * 10 + 5) + 1]);
    try std.testing.expectEqual(1, t1[2 * (1 * 10 + 4) + 1]);
    try std.testing.expectEqual(0, t1[2 * (1 * 10 + 6) + 1]);
    // Plus: two diagonal neighbours do not count, two straight ones do
    // (born with exactly 2).
    @memset(&b, 0);
    b[4 * 10 + 4] = 1;
    b[6 * 10 + 6] = 1;
    ruleStep(rules[1], 10, &b, &t1);
    try std.testing.expectEqual(0, t1[2 * (5 * 10 + 5) + 1]);
    @memset(&b, 0);
    b[4 * 10 + 5] = 1;
    b[6 * 10 + 5] = 1;
    ruleStep(rules[1], 10, &b, &t1);
    try std.testing.expectEqual(1, t1[2 * (5 * 10 + 5) + 1]);
}

test "challenge sets: shapes, one-hot targets, every arm present" {
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .spirals, .level = 5, .rows = 500, .test_rows = 100 });
    defer s.deinit(a);
    try std.testing.expectEqual(5, s.outputs);
    var count: [5]usize = @splat(0);
    for (0..500) |i| {
        var sum: f32 = 0;
        for (s.y[i * 5 ..][0..5], 0..) |v, k| {
            sum += v;
            if (v == 1) count[k] += 1;
        }
        try std.testing.expectEqual(1, sum);
        try std.testing.expect(@abs(s.x[2 * i]) <= 1 and @abs(s.x[2 * i + 1]) <= 1);
    }
    for (count) |c| try std.testing.expect(c > 50);
    try std.testing.expectError(error.BadLevel, make(a, .{ .kind = .spirals, .level = 1 }));
    var g = try make(a, .{ .kind = .galaxy, .level = 2, .rows = 100, .test_rows = 10 });
    defer g.deinit(a);
    try std.testing.expectEqual(.mse, std.meta.activeTag(g.loss()));
}

test "random rules: 3 to 8 cells, read exactly their neighbourhood, change boards both ways" {
    var prng: std.Random.DefaultPrng = .init(2);
    const r = prng.random();
    for (0..random_rule_count) |i| {
        const rule = randomRule(@intCast(i));
        const m = rule.mask.?;
        try std.testing.expect(@popCount(m) >= 3 and @popCount(m) <= 8);
        try std.testing.expectEqual(0, (m >> 12) & 1);
        try std.testing.expectEqual(rule.needs(), m | 1 << 12);
        // The centre cell (5, 5) of a 10x10 board: flip each window cell.
        var b: [100]f32 = undefined;
        var t0: [200]f32 = undefined;
        var t1: [200]f32 = undefined;
        var moved_inside = false;
        for (0..40) |_| {
            for (&b) |*v| v.* = if (r.boolean()) 1 else 0;
            ruleStep(rule, 10, &b, &t0);
            for (0..5) |ky| for (0..5) |kx| {
                if (ky == 2 and kx == 2) continue;
                const cell = (3 + ky) * 10 + (3 + kx);
                b[cell] = 1 - b[cell];
                ruleStep(rule, 10, &b, &t1);
                b[cell] = 1 - b[cell];
                const changed = t0[2 * 55] != t1[2 * 55];
                const inside = (m >> @intCast(ky * 5 + kx)) & 1 == 1;
                if (!inside) try std.testing.expect(!changed);
                if (inside and changed) moved_inside = true;
            };
        }
        try std.testing.expect(moved_inside);
    }
    // Deterministic.
    try std.testing.expectEqual(randomRule(7), randomRule(7));
}
