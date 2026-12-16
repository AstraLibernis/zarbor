// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/missingness.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const together = @import("audit").missingness.together;
const phi = @import("audit").missingness.phi;
const tbl = @import("audit").table;

const testing = std.testing;

test "phi by hand" {
    // n = 100, a missing in 10, b in 10, both in 10: identical → 1.
    try testing.expectApproxEqAbs(@as(f64, 1), phi(100, 10, 10, 10), 1e-12);
    // Never together, 50/50 each: −1.
    try testing.expectApproxEqAbs(@as(f64, -1), phi(100, 0, 50, 50), 1e-12);
    // Independent: both = 10·20/100 = 2 → 0.
    try testing.expectApproxEqAbs(@as(f64, 0), phi(100, 2, 10, 20), 1e-12);
    try testing.expectEqual(@as(f64, 0), phi(100, 0, 0, 10));
}

fn analyzed(arena: std.mem.Allocator, train: []const u8, tst: ?[]const u8) !an.Analysis {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train", train));
    if (tst) |t| try tables.append(arena, try tbl.parse(arena, .@"test", "test", t));
    return an.analyze(arena, tables.items, .{ .target = "y", .shift_warn = 1, .adversarial = false });
}

test "columns missing together are paired; independent ones are not; near-empty rows counted" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,a,b,c,d,e,y\n");
    for (0..1000) |i| {
        // a and b: missing on the same 100 rows (a form section skipped).
        // c: missing on its own 100 rows, unrelated. d: never missing.
        const ab = i % 10 == 0;
        const c = (i * 7) % 10 == 3;
        // e: missing everywhere — must not make c's rows look near-empty.
        try csv.print(arena, "{d},{s},{s},{s},{d},,{d}\n", .{ i, if (ab) "" else "1", if (ab) "" else "2", if (c) "" else "x", i % 5, i % 2 });
    }
    const a = try analyzed(arena, csv.items, null);
    try testing.expectEqual(@as(usize, 1), a.missing_together.len);
    try testing.expectEqualStrings("a", a.columns[a.missing_together[0].a].name);
    try testing.expectEqualStrings("b", a.columns[a.missing_together[0].b].name);
    try testing.expectEqual(@as(usize, 100), a.missing_together[0].both);
    // Rows 0, 10, … miss a and b (2 of 4 features): near-empty. Where c is
    // also missing they miss 3. Rows missing only c miss 1 of 4: not counted.
    var near: ?[]const u8 = null;
    for (a.findings.items) |f| if (f.code == .missing_together and std.mem.find(u8, f.msg, "near-empty") != null) {
        near = f.msg;
    };
    try testing.expect(std.mem.startsWith(u8, near.?, "100 rows"));
}

test "missing in test but never in train is a warning; a shifted share too; similar shares are not" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var train: std.ArrayList(u8) = .empty;
    var tst: std.ArrayList(u8) = .empty;
    try train.appendSlice(arena, "id,never,shifted,same,mild,y\n");
    try tst.appendSlice(arena, "id,never,shifted,same,mild\n");
    for (0..4000) |i| {
        // shifted: 2% missing in train, 20% in test. same: 5% in both.
        // mild: 10% against 16% — real (z ≈ 8) but under twice.
        try train.print(arena, "{d},1,{s},{s},{s},{d}\n", .{ i, if (i % 50 == 0) "" else "1", if (i % 20 == 0) "" else "1", if (i % 10 == 0) "" else "1", i % 2 });
        try tst.print(arena, "{d},{s},{s},{s},{s}\n", .{ 9000 + i, if (i % 25 == 0) "" else "1", if (i % 5 == 0) "" else "1", if (i % 20 == 0) "" else "1", if (i % 50 < 8) "" else "1" });
    }
    const a = try analyzed(arena, train.items, tst.items);
    var warned = [4]bool{ false, false, false, false };
    var never_msg = false;
    for (a.findings.items) |f| if (f.code == .missing_together and f.sev == .warn) {
        for ([_][]const u8{ "never", "shifted", "same", "mild" }, 0..) |name, k| warned[k] = warned[k] or std.mem.eql(u8, f.column.?, name);
        never_msg = never_msg or std.mem.find(u8, f.msg, "never in train") != null;
    };
    try testing.expect(warned[0] and warned[1] and !warned[2] and !warned[3]);
    try testing.expect(never_msg);
}

test "a partial overlap is not 'missing together'" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,a,p,y\n");
    // p is missing on a's 100 rows and 100 more: φ = 2/3.
    for (0..1000) |i| try csv.print(arena, "{d},{s},{s},{d}\n", .{ i, if (i % 10 == 0) "" else "1", if (i % 10 == 0 or i % 10 == 5) "" else "1", i % 2 });
    const a = try analyzed(arena, csv.items, null);
    try testing.expectEqual(@as(usize, 0), a.missing_together.len);
}

test "an entirely empty column does not count as a feature for near-empty rows" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,a,b,c,empty,y\n");
    // Three real features (too few for the near-empty check) plus one empty
    // column: counted, it would make four and every row "half missing".
    for (0..400) |i| try csv.print(arena, "{d},{s},{s},1,,{d}\n", .{ i, if (i % 4 == 0) "" else "1", if (i % 4 == 1) "" else "1", i % 2 });
    const a = try analyzed(arena, csv.items, null);
    for (a.findings.items) |f| try testing.expect(std.mem.find(u8, f.msg, "near-empty") == null);
}
