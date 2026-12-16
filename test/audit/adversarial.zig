// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/adversarial.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const zarbor = @import("zarbor");
const an = @import("audit").analyze;
const max_rows_per_side = @import("audit").adversarial.max_rows_per_side;
const Result = @import("audit").adversarial.Result;
const isDrift = @import("audit").adversarial.isDrift;
const run = @import("audit").adversarial.run;
const write = @import("audit").adversarial.write;
const tbl = @import("audit").table;
const noise = @import("audit").adversarial.noise;
const files = @import("audit").adversarial.files;

const testing = std.testing;

fn analyzedThreads(arena: std.mem.Allocator, train: []const u8, tst: []const u8, threads: u32) !an.Analysis {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train", train));
    try tables.append(arena, try tbl.parse(arena, .@"test", "test", tst));
    // testing.allocator is thread-safe and reports anything zarbor leaks.
    return an.analyze(arena, tables.items, .{ .shift_warn = 1, .zarbor_gpa = testing.allocator, .threads = threads });
}

fn analyzed(arena: std.mem.Allocator, train: []const u8, tst: []const u8) !an.Analysis {
    return analyzedThreads(arena, train, tst, 0);
}

test "identical distributions: AUC near 0.5, no drift reported" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const f = try files(arena, 0);
    const a = try analyzed(arena, f[0], f[1]);
    const r = a.adversarial[0];
    try testing.expect(@abs(r.auc - 0.5) < 0.05);
    try testing.expect(!isDrift(r));
    for (a.findings.items) |fd| if (fd.code == .adversarial) try testing.expect(fd.sev == .info);
}

test "a shifted feature is detected and named first" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const f = try files(arena, 0.3);
    const a = try analyzed(arena, f[0], f[1]);
    const r = a.adversarial[0];
    try testing.expect(isDrift(r));
    try testing.expectEqualStrings("b", a.columns[r.top[0].column].name);
    try testing.expect(r.top[0].drop > 0.1);
    try testing.expect(r.top[1].drop < 0.02);
    var warned = false;
    for (a.findings.items) |fd| warned = warned or (fd.code == .adversarial and fd.sev == .warn);
    try testing.expect(warned);
}

test "wide categoricals are pooled to zarbor's limit" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var files_: [2]std.ArrayList(u8) = .{ .empty, .empty };
    for (&files_, 0..) |*csv, side| {
        try csv.appendSlice(arena, "id,user,x\n");
        for (0..1500) |i| try csv.print(arena, "{d},u{d},{d:.4}\n", .{ side * 1500 + i, i % 600, noise(i + side * 7919, 4) });
    }
    const a = try analyzed(arena, files_[0].items, files_[1].items);
    try testing.expectEqual(@as(usize, 1), a.adversarial.len);
    try testing.expect(!isDrift(a.adversarial[0]));
}

test "too few rows: not run" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,x\n0,1\n1,2\n", "id,x\n2,3\n");
    try testing.expectEqual(@as(usize, 0), a.adversarial.len);
}

test "the same result, bit for bit, on 1, 3 and 16 threads" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const f = try files(arena, 0.1);
    var first: ?Result = null;
    for ([_]u32{ 1, 3, 16 }) |threads| {
        const a = try analyzedThreads(arena, f[0], f[1], threads);
        const r = a.adversarial[0];
        if (first) |want| {
            try testing.expectEqual(want.auc, r.auc);
            for (want.top, r.top) |x, y| {
                try testing.expectEqual(x.column, y.column);
                try testing.expectEqual(x.drop, y.drop);
            }
        } else first = r;
    }
}

test "the full sample size: 2 × 10 000 rows do not overflow" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var f: [2]std.ArrayList(u8) = .{ .empty, .empty };
    for (&f, 0..) |*csv, side| {
        try csv.appendSlice(arena, "id,x\n");
        for (0..max_rows_per_side + 500) |i| try csv.print(arena, "{d},{d:.4}\n", .{ side * 20_000 + i, noise(side * 20_000 + i, 5) });
    }
    const a = try analyzed(arena, f[0].items, f[1].items);
    try testing.expectEqual(@as(usize, max_rows_per_side), a.adversarial[0].rows_per_side);
}

test "the report names features only when the files can be told apart" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]f64{ 0, 0.3 }) |shift| {
        const f = try files(arena, shift);
        const a = try analyzed(arena, f[0], f[1]);
        var buf: std.Io.Writer.Allocating = .init(arena);
        try write(&buf.writer, &a);
        const named = std.mem.find(u8, buf.written(), "AUC lost when shuffled") != null;
        try testing.expectEqual(shift > 0, named);
    }
}

test "isDrift needs both a large gap and z beyond chance" {
    const base: Result = .{ .a = .train, .b = .@"test", .rows_per_side = 100, .auc = 0.65, .drift = 0.3, .z = 2, .top = &.{} };
    try testing.expect(!isDrift(base));
    var big = base;
    big.z = 8;
    try testing.expect(isDrift(big));
    var small = big;
    small.drift = 0.05;
    try testing.expect(!isDrift(small));
}

test "wide categoricals keep their most frequent levels, wherever they first appear" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // 600 rare filler levels come first, so the frequent ones get ids past
    // 254. Train's frequent levels are h0–h4, test's h5–h9: kept apart, the
    // files separate; pooled by id, they would not.
    var f: [2]std.ArrayList(u8) = .{ .empty, .empty };
    for (&f, 0..) |*csv, side| {
        try csv.appendSlice(arena, "id,lvl\n");
        for (0..600) |i| try csv.print(arena, "{d},f{d}\n", .{ side * 5000 + i, i });
        for (0..2000) |i| try csv.print(arena, "{d},h{d}\n", .{ side * 5000 + 600 + i, side * 5 + i % 5 });
    }
    const a = try analyzed(arena, f[0].items, f[1].items);
    try testing.expect(isDrift(a.adversarial[0]));
    try testing.expect(a.adversarial[0].drift > 0.5);
}
