// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/discrete.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const tr = @import("audit").target_rate;
const Kind = @import("audit").discrete.Kind;
const order = @import("audit").discrete.order;
const classify = @import("audit").discrete.classify;
const linearity = @import("audit").discrete.linearity;
const tbl = @import("audit").table;

const testing = std.testing;

fn analyzed(arena: std.mem.Allocator, train: []const u8, tst: ?[]const u8) !an.Analysis {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train", train));
    if (tst) |t| try tables.append(arena, try tbl.parse(arena, .@"test", "test", t));
    return an.analyze(arena, tables.items, .{ .target = "y", .shift_warn = 1 });
}

test "classify" {
    try testing.expectEqual(Kind.binary, classify(&.{ 0, 1 }));
    try testing.expectEqual(Kind.scale, classify(&.{ 0, 1, 2, 3, 4, 5 }));
    try testing.expectEqual(Kind.codes, classify(&.{ 1, 2, 5, 9 }));
    try testing.expectEqual(Kind.decimals, classify(&.{ 0.5, 1, 1.5 }));
}

test "kinds over every file; more than 10 values is not discrete" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var train: std.ArrayList(u8) = .empty;
    try train.appendSlice(arena, "id,rating,code,many,y\n");
    const codes = [_]u8{ 1, 3, 7 };
    for (0..60) |i| try train.print(arena, "{d},{d},{d},{d},{d}\n", .{ i, i % 5, codes[i % 3], i % 11, i % 2 });
    // Test adds rating 5: the scale is 0–5 over both files.
    const a = try analyzed(arena, train.items, "id,rating,code,many\n100,5,1,0\n");
    try testing.expectEqual(Kind.scale, a.columns[1].discrete.?.kind);
    try testing.expectEqual(@as(usize, 6), a.columns[1].discrete.?.values.len);
    try testing.expectEqual(Kind.codes, a.columns[2].discrete.?.kind);
    try testing.expect(a.columns[3].discrete == null);
    var notes: usize = 0;
    for (a.findings.items) |f| notes += @intFromBool(f.code == .discrete_numeric and f.column == null);
    try testing.expectEqual(@as(usize, 2), notes); // one per kind present
}

test "linearity: an in-order scale passes; a special end value is named" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]bool{ false, true }) |special_zero| {
        var csv: std.ArrayList(u8) = .empty;
        try csv.appendSlice(arena, "id,r,y\n");
        // Rate rises 10% per step from 1 to 5. With `special_zero`, the
        // value 0 behaves like the top of the scale ("not applicable" rows
        // that are mostly satisfied); without, 0 continues the line.
        var id: usize = 0;
        for (0..6) |v| for (0..400) |j| {
            const rate: usize = if (v == 0 and special_zero) 90 else 10 + 10 * v;
            try csv.print(arena, "{d},{d},{d}\n", .{ id, v, @intFromBool(j % 100 < rate) });
            id += 1;
        };
        const a = try analyzed(arena, csv.items, null);
        var msg: ?[]const u8 = null;
        for (a.findings.items) |f| if (f.code == .discrete_numeric and f.column != null) {
            msg = f.msg;
        };
        if (special_zero) {
            try testing.expect(std.mem.find(u8, msg.?, "the end value 0 departs most") != null);
        } else {
            try testing.expect(msg == null);
        }
    }
}

test "linearity numbers on a hand-checked case" {
    // Values 0, 1, 2 with equal weight and means 0, 1, 0: the best line is
    // flat (slope 0), so it explains nothing; the middle value departs most.
    const rows = [_]tr.Row{
        .{ .kind = .value, .label = "0", .train_count = 10, .train_share = 0, .test_share = null, .rate = 0, .extra_rate = null, .labelled = 10, .value = 0 },
        .{ .kind = .value, .label = "1", .train_count = 10, .train_share = 0, .test_share = null, .rate = 1, .extra_rate = null, .labelled = 10, .value = 1 },
        .{ .kind = .value, .label = "2", .train_count = 10, .train_share = 0, .test_share = null, .rate = 0, .extra_rate = null, .labelled = 10, .value = 2 },
    };
    const lin = linearity(&rows, 10).?;
    try testing.expectApproxEqAbs(@as(f64, 0), lin.share, 1e-12);
    try testing.expectEqual(@as(f64, 1), lin.worst);
    // between = 10·(1/3)² + 10·(2/3)² + 10·(1/3)² = 60/9; η² = (60/9)/10.
    try testing.expectApproxEqAbs(@as(f64, 6.0 / 9.0), lin.eta2, 1e-12);
}

test "a middle value that breaks the order is a bend, not a special code" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,r,y\n");
    // Rate 20% at 1, 2, 4, 5 but 80% at 3: a peak in the middle.
    var id: usize = 0;
    for (1..6) |v| for (0..400) |j| {
        const rate: usize = if (v == 3) 80 else 20;
        try csv.print(arena, "{d},{d},{d}\n", .{ id, v, @intFromBool(j % 100 < rate) });
        id += 1;
    };
    const a = try analyzed(arena, csv.items, null);
    var msg: ?[]const u8 = null;
    for (a.findings.items) |f| if (f.code == .discrete_numeric and f.column != null) {
        msg = f.msg;
    };
    try testing.expect(std.mem.find(u8, msg.?, "bends most at 3") != null);
    try testing.expect(std.mem.find(u8, msg.?, "special code") == null);
}

test "a bend that explains almost nothing is not reported" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,r,y\n");
    // Rates zig-zag 50% / 51%: far from a line, but η² ≈ 0.0001.
    var id: usize = 0;
    for (1..6) |v| for (0..1000) |j| {
        const rate: usize = if (v % 2 == 0) 51 else 50;
        try csv.print(arena, "{d},{d},{d}\n", .{ id, v, @intFromBool(j % 100 < rate) });
        id += 1;
    };
    const a = try analyzed(arena, csv.items, null);
    for (a.findings.items) |f| try testing.expect(!(f.code == .discrete_numeric and f.column != null));
}
