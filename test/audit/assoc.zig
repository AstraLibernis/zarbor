// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/assoc.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const high = @import("audit").assoc.high;
const Col = @import("audit").assoc.Col;
const ranks = @import("audit").assoc.ranks;
const pearson = @import("audit").assoc.pearson;
const standardise = @import("audit").assoc.standardise;
const spearman = @import("audit").assoc.spearman;
const cramersV = @import("audit").assoc.cramersV;
const correlationRatio = @import("audit").assoc.correlationRatio;
const tbl = @import("audit").table;

const testing = std.testing;

test "ranks: ties averaged, missing kept missing" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const r = try ranks(arena_state.allocator(), &.{ 10, std.math.nan(f64), 30, 10, 20 });
    try testing.expectEqual(@as(f64, 1.5), r[0]);
    try testing.expect(std.math.isNan(r[1]));
    try testing.expectEqual(@as(f64, 4), r[2]);
    try testing.expectEqual(@as(f64, 1.5), r[3]);
    try testing.expectEqual(@as(f64, 3), r[4]);
}

test "pearson on ranks: monotone is ±1, pairwise missing dropped" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var x: [20]f64 = undefined;
    var y: [20]f64 = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = @floatFromInt(i);
        b.* = -@as(f64, @floatFromInt(i * i));
    }
    y[3] = std.math.nan(f64);
    // i and −i² are not linear, but their ranks are exactly opposite —
    // also when y misses a value and the pair is re-ranked without it.
    try testing.expect(pearson(&x, &y).? > -0.99);
    const cx: Col = .{ .index = 0, .kind = .numeric, .raw = &x, .rank = try ranks(arena, &x), .missing = 0 };
    const cy: Col = .{ .index = 1, .kind = .numeric, .raw = &y, .rank = try ranks(arena, &y), .missing = 1 };
    try testing.expectApproxEqAbs(@as(f64, -1), (try spearman(arena, cx, cy)).?, 1e-12);
    try testing.expectEqual(@as(?f64, null), pearson(cx.rank[0..5], cy.rank[0..5]));
}

test "Cramér's V: identical columns ~1, independent ~0, constant 0" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var x: [400]u32 = undefined;
    var y: [400]u32 = undefined;
    var z: [400]u32 = undefined;
    for (&x, &y, &z, 0..) |*a, *b, *c, i| {
        a.* = @intCast(i % 4);
        b.* = @intCast((i / 4) % 3); // balanced and independent of x
        c.* = 0;
    }
    try testing.expect((try cramersV(arena, &x, 4, &x, 4)).? > 0.99);
    try testing.expect((try cramersV(arena, &x, 4, &y, 3)).? < 0.05);
    try testing.expectEqual(@as(f64, 0), (try cramersV(arena, &x, 4, &z, 1)).?);
}

test "Cramér's V by hand on a 2×2 table" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    // Table [[30, 10], [10, 30]], n = 80: χ² = 20, φ² = 0.25,
    // φ²c = 0.25 − 1/79, rc = kc = 2 − 1/79, V = √(φ²c / (1 − 1/79)).
    var x: [80]u32 = undefined;
    var y: [80]u32 = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = if (i < 40) 0 else 1;
        b.* = if (i < 30 or (i >= 40 and i < 50)) 0 else 1;
    }
    const want = @sqrt((0.25 - 1.0 / 79.0) / (1 - 1.0 / 79.0));
    try testing.expectApproxEqAbs(want, (try cramersV(arena_state.allocator(), &x, 2, &y, 2)).?, 1e-12);
}

test "correlation ratio: groups explain all, none" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var v: [30]f64 = undefined;
    var g: [30]u32 = undefined;
    for (&v, &g, 0..) |*x, *l, i| {
        l.* = @intCast(i % 3);
        x.* = @floatFromInt(i % 3);
    }
    try testing.expectApproxEqAbs(@as(f64, 1), (try correlationRatio(arena, &v, &g, 3)).?, 1e-12);
    for (&v, 0..) |*x, i| x.* = @floatFromInt(i / 3 % 2); // same mean in every group
    try testing.expectApproxEqAbs(@as(f64, 0), (try correlationRatio(arena, &v, &g, 3)).?, 1e-12);
}

test "a derived column is flagged; wide categoricals are skipped and listed" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,x_squared,noise,user,y\n");
    for (0..500) |i| {
        const x: f64 = @floatFromInt(i % 97);
        try csv.print(arena, "{d},{d},{d},{d},u{d},{d}\n", .{ i, x, x * x, (i * 7919) % 101, i % 150, i % 2 });
    }
    var tables = [_]tbl.Table{try tbl.parse(arena, .train, "train", csv.items)};
    const a = try an.analyze(arena, &tables, .{ .shift_warn = 1 });
    const top = a.associations[0];
    try testing.expectEqualStrings("x", a.columns[top.a].name);
    try testing.expectEqualStrings("x_squared", a.columns[top.b].name);
    try testing.expectApproxEqAbs(@as(f64, 1), top.value, 1e-12);
    var high_n: usize = 0;
    var skipped_note = false;
    for (a.findings.items) |f| if (f.code == .association) {
        high_n += @intFromBool(f.sev == .warn);
        skipped_note = skipped_note or std.mem.find(u8, f.msg, "user") != null;
    };
    try testing.expectEqual(@as(usize, 1), high_n);
    try testing.expect(skipped_note);
    for (a.associations) |p| try testing.expect(!std.mem.eql(u8, a.columns[p.a].name, "user") and !std.mem.eql(u8, a.columns[p.b].name, "user"));
}

test "spearman: the one-pass path agrees with the two-pass one" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var x: [300]f64 = undefined;
    var y: [300]f64 = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = @floatFromInt((i * 37) % 101);
        b.* = @floatFromInt((i * 53) % 89 + (i % 7));
    }
    const rx = try ranks(arena, &x);
    const ry = try ranks(arena, &y);
    const cx: Col = .{ .index = 0, .kind = .numeric, .raw = &x, .rank = rx, .z = try standardise(arena, rx) };
    const cy: Col = .{ .index = 1, .kind = .numeric, .raw = &y, .rank = ry, .z = try standardise(arena, ry) };
    try testing.expectApproxEqAbs(pearson(rx, ry).?, (try spearman(arena, cx, cy)).?, 1e-12);
}

test "Cramér's V leaves missing levels out" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var x: [200]u32 = undefined;
    var y: [200]u32 = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = @intCast(i % 2);
        // Identical to x where present; every 5th row missing.
        b.* = if (i % 5 == 0) an.no_level else @intCast(i % 2);
    }
    try testing.expect((try cramersV(arena, &x, 2, &y, 2)).? > 0.99);
}

test "strong negative pairs rank with strong positive ones; moderate pairs are not flagged" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,neg_x,half,y\n");
    for (0..600) |i| {
        const x: f64 = @floatFromInt(i % 97);
        // `half` follows x about 70% of the way: ρ ≈ 0.7.
        const half = x + @as(f64, @floatFromInt((i * 7919) % 61));
        try csv.print(arena, "{d},{d},{d},{d},{d}\n", .{ i, x, -x, half, i % 2 });
    }
    var tables = [_]tbl.Table{try tbl.parse(arena, .train, "train", csv.items)};
    const a = try an.analyze(arena, &tables, .{ .shift_warn = 1 });
    try testing.expectApproxEqAbs(@as(f64, -1), a.associations[0].value, 1e-12);
    const moderate = a.associations[1].strength();
    try testing.expect(moderate > 0.5 and moderate < high);
    var flagged: usize = 0;
    for (a.findings.items) |f| flagged += @intFromBool(f.code == .association and f.sev == .warn);
    try testing.expectEqual(@as(usize, 1), flagged);
}
