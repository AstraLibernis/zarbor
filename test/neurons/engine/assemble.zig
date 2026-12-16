// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/assemble.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Allocator = std.mem.Allocator;
const greedy = @import("zneuro").assemble.greedy;
const repair = @import("zneuro").assemble.repair;
const Line = @import("zneuro").assemble.Line;

fn sortedCopy(a: Allocator, s: []const usize) ![]usize {
    const c = try a.dupe(usize, s);
    std.mem.sort(usize, c, {}, std.sort.asc(usize));
    return c;
}

test "greedy is blocked by a confident wrong part; repair bans it" {
    const a = std.testing.allocator;
    // Target 2 in [0, 2): the right parts are at 0 and 1; the part at 0.5
    // is scored highest and blocks both.
    const l: Line = .{ .pos = &.{ 0, 0.5, 1 } };
    const scores = [_]f32{ 1.4, 2.2, 1.4 };
    var g = try greedy(a, l, &scores, 2);
    defer g.deinit(a);
    try std.testing.expect(!g.complete);
    try std.testing.expectEqualSlices(usize, &.{1}, g.placed);
    var r = try repair(a, l, &scores, 2, .{});
    defer r.deinit(a);
    try std.testing.expect(r.complete);
    const s = try sortedCopy(a, r.placed);
    defer a.free(s);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2 }, s);
}

test "repair: two confident blockers, four right parts, one ban per round" {
    const a = std.testing.allocator;
    const l: Line = .{ .pos = &.{ 0, 1, 2, 3, 0.5, 2.5 } };
    const scores = [_]f32{ 1.4, 1.4, 1.4, 1.4, 2.2, 2.2 };
    var r = try repair(a, l, &scores, 4, .{});
    defer r.deinit(a);
    try std.testing.expect(r.complete);
    const s = try sortedCopy(a, r.placed);
    defer a.free(s);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, s);
    // One round removes one blocker: 3 of 4.
    var one = try repair(a, l, &scores, 4, .{ .rounds = 1 });
    defer one.deinit(a);
    try std.testing.expectEqual(3, one.placed.len);
    // No rounds: plain greedy.
    var none = try repair(a, l, &scores, 4, .{ .rounds = 0 });
    defer none.deinit(a);
    try std.testing.expectEqual(2, none.placed.len);
}

test "never more than the target, everything placed fits; an easy case is plain greedy" {
    const a = std.testing.allocator;
    var pos: [40]f32 = undefined;
    var scores: [40]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(5);
    for (&pos, &scores, 0..) |*p, *s, i| {
        p.* = @as(f32, @floatFromInt(i)) * 0.5;
        // Whole numbers belong; halves do not.
        s.* = if (i % 2 == 0) 2 + prng.random().float(f32) else -2 - prng.random().float(f32);
    }
    const l: Line = .{ .pos = &pos };
    for ([_]usize{ 5, 20 }) |target| {
        var g = try greedy(a, l, &scores, target);
        defer g.deinit(a);
        var r = try repair(a, l, &scores, target, .{});
        defer r.deinit(a);
        try std.testing.expect(g.complete and r.complete);
        try std.testing.expectEqualSlices(usize, g.placed, r.placed);
        for (r.placed, 0..) |p, i| try std.testing.expect(l.fits(r.placed[0..i], p));
    }
    // More than fits: stops at what fits (20 here), not complete.
    var full = try repair(a, l, &scores, 30, .{});
    defer full.deinit(a);
    try std.testing.expect(!full.complete);
    try std.testing.expectEqual(20, full.placed.len);
}
