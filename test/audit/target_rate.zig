// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/target_rate.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const bars = @import("audit").bars;
const max_rows = @import("audit").target_rate.max_rows;
const Row = @import("audit").target_rate.Row;
const Feature = @import("audit").target_rate.Feature;
const Layout = @import("audit").target_rate.Layout;
const binEdges = @import("audit").target_rate.binEdges;
const run = @import("audit").target_rate.run;
const share = @import("audit").target_rate.share;
const write = @import("audit").target_rate.write;
const tbl = @import("audit").table;
const feature = @import("audit").target_rate.feature;

const testing = std.testing;

fn analyzed(arena: std.mem.Allocator, train: []const u8, tst: ?[]const u8) !an.Analysis {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train", train));
    if (tst) |t| try tables.append(arena, try tbl.parse(arena, .@"test", "test", t));
    return an.analyze(arena, tables.items, .{ .target = "y", .shift_warn = 1 });
}

fn rowByLabel(f: *const Feature, label: []const u8) *const Row {
    for (f.rows) |*r| if (std.mem.eql(u8, r.label, label)) return r;
    unreachable; // zsnag:ok test helper: the fixture has the row
}

test "categorical: rates per level, shares per file, missing row, boolean target" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,c,y\n0,a,True\n1,a,False\n2,a,True\n3,b,False\n4,,True\n", "id,c\n5,a\n6,b\n7,b\n8,b\n");
    try testing.expectEqualStrings("True", a.target_mode.binary.label);
    const f = feature(&a, "c");
    const ra = rowByLabel(f, "a");
    try testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), ra.rate.?, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.6), ra.train_share, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.25), ra.test_share.?, 1e-12);
    try testing.expectEqual(@as(f64, 0), rowByLabel(f, "b").rate.?);
    const miss = rowByLabel(f, "(missing)");
    try testing.expectEqual(@as(f64, 1), miss.rate.?);
    try testing.expectEqual(@as(?f64, 0), miss.test_share);
}

test "categorical: levels past max_rows pool into other, test matched against it" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,c,y\n");
    // Level Lk appears 20 − k times: L0 most common. 12 levels > max_rows.
    var id: usize = 0;
    for (0..12) |k| for (0..20 - k) |_| {
        try csv.print(arena, "{d},L{d},{d}\n", .{ id, k, @intFromBool(k >= 9) });
        id += 1;
    };
    const a = try analyzed(arena, csv.items, "id,c\n900,L0\n901,L11\n");
    const f = feature(&a, "c");
    try testing.expectEqual(@as(usize, max_rows - 1 + 1 + 0), f.rows.len); // 9 shown + other; no missing
    try testing.expectEqualStrings("L0", f.rows[0].label);
    const other = rowByLabel(f, "other (3 levels)");
    try testing.expectEqual(@as(usize, 11 + 10 + 9), other.train_count);
    try testing.expectEqual(@as(f64, 1), other.rate.?);
    try testing.expectApproxEqAbs(@as(f64, 0.5), other.test_share.?, 1e-12);
}

test "numeric: few values get a row each; test-only values go to other" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,x,y\n0,1,1\n1,1,1\n2,2,0\n3,3,0\n4,3,1\n", "id,x\n5,1\n6,7\n");
    const f = feature(&a, "x");
    try testing.expect(!f.binned);
    try testing.expectEqual(@as(f64, 1), rowByLabel(f, "1").rate.?);
    try testing.expectApproxEqAbs(@as(f64, 0.5), rowByLabel(f, "3").rate.?, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), rowByLabel(f, "other values").test_share.?, 1e-12);
}

test "numeric: equal-count bins, a run is never split, end bins take out-of-range test values" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,y\n");
    // 50 zeros then 1..50: the low quantiles all equal 0 and must merge.
    for (0..100) |i| {
        const x: usize = if (i < 50) 0 else i - 49;
        try csv.print(arena, "{d},{d},{d}\n", .{ i, x, @intFromBool(x > 25) });
    }
    const a = try analyzed(arena, csv.items, "id,x\n200,-5\n201,999\n");
    const f = feature(&a, "x");
    try testing.expect(f.binned);
    // The zeros are one bin, labelled by their value.
    try testing.expectEqualStrings("0", f.rows[0].label);
    try testing.expectEqual(@as(usize, 50), f.rows[0].train_count);
    try testing.expectEqual(@as(f64, 0), f.rows[0].rate.?);
    var total: usize = 0;
    for (f.rows) |r| total += r.train_count;
    try testing.expectEqual(@as(usize, 100), total);
    const last = f.rows[f.rows.len - 1]; // no (missing) row: none missing
    try testing.expect(last.kind == .value);
    try testing.expect(std.mem.endsWith(u8, last.label, ", 50]"));
    try testing.expectApproxEqAbs(@as(f64, 0.5), f.rows[0].test_share.?, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), last.test_share.?, 1e-12);
}

test "numeric target: rate is the mean" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,c,y\n0,a,1.5\n1,a,2.5\n2,b,10\n", null);
    try testing.expect(a.target_mode == .mean);
    try testing.expectApproxEqAbs(@as(f64, 2), rowByLabel(feature(&a, "c"), "a").rate.?, 1e-12);
}

test "pure rate: found when big enough, not for small groups" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,c,y\n");
    // "p": 40 rows all positive (pure, big). "q": 5 rows all negative
    // (pure, too small). "m": 100 mixed.
    var id: usize = 0;
    for (0..40) |_| {
        try csv.print(arena, "{d},p,1\n", .{id});
        id += 1;
    }
    for (0..5) |_| {
        try csv.print(arena, "{d},q,0\n", .{id});
        id += 1;
    }
    for (0..100) |i| {
        try csv.print(arena, "{d},m,{d}\n", .{ id, i % 2 });
        id += 1;
    }
    const a = try analyzed(arena, csv.items, null);
    var pure: usize = 0;
    var msg: []const u8 = "";
    for (a.findings.items) |fd| if (fd.code == .pure_rate) {
        pure += 1;
        msg = fd.msg;
    };
    try testing.expectEqual(@as(usize, 1), pure);
    try testing.expect(std.mem.startsWith(u8, msg, "c = p (40 rows"));
}

test "report section renders bars and the rate header" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = try analyzed(arena, "id,c,y\n0,a,True\n1,b,False\n", "id,c\n2,a\n");
    var buf: std.Io.Writer.Allocating = .init(arena);
    try write(&buf.writer, &a, 0);
    const text = buf.written();
    try testing.expect(std.mem.find(u8, text, "rate = share of y = True") != null);
    try testing.expect(std.mem.find(u8, text, "train  50.0% █████       test 100.0% ██████████  rate 100.0% ██████████") != null);
}

test "bins: a 91% spike is one bin and the rest is still split" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var s: [1000]f64 = undefined;
    for (&s, 0..) |*x, i| x.* = if (i < 910) 0 else @floatFromInt(i);
    const e = try binEdges(arena, &s, 10);
    try testing.expectEqual(@as(usize, 10), e.single.len);
    try testing.expect(e.single[0]);
    try testing.expectEqual(@as(f64, 0), e.edges[0]);
    try testing.expectEqual(@as(f64, 910), e.edges[1]);
    try testing.expectEqual(@as(f64, 999), e.edges[e.edges.len - 1]);
    for (e.edges[1 .. e.edges.len - 1], e.edges[2..]) |a, b| try testing.expect(a < b);
}

test "bins: runs stay whole, and every value lands in the bin whose range holds it" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const s = [_]f64{ 1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 5, 6, 7, 7, 8, 9, 9, 9, 9, 9 };
    const e = try binEdges(arena, &s, 4);
    var l: Layout = .{ .binned = true, .points = e.edges };
    const c: an.Column = .{ .name = "x", .use = .feature, .kind = .numeric };
    var p: an.PerTable = .{ .src = 0, .n = s.len, .num = @constCast(&s) };
    _ = &p;
    _ = &l;
    for (s, 0..) |x, r| {
        const b = l.rowOf(&c, &p, r);
        try testing.expect(x >= e.edges[b]);
        if (b + 2 < e.edges.len) try testing.expect(x < e.edges[b + 1]) else try testing.expect(x <= e.edges[b + 1]);
    }
    // No run is split: equal values share a bin.
    for (s[1..], s[0 .. s.len - 1], 1..) |x, prev, r| if (x == prev)
        try testing.expectEqual(l.rowOf(&c, &p, r - 1), l.rowOf(&c, &p, r));
}

test "rows with a missing target are left out of the rate, not counted as 0" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,c,y\n0,a,1\n1,a,\n2,a,1\n3,b,0\n", null);
    try testing.expectEqual(@as(f64, 1), rowByLabel(feature(&a, "c"), "a").rate.?);
}

test "a two-class target that is not boolean rates its minority class" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = try analyzed(arena_state.allocator(), "id,c,y\n0,a,cat\n1,a,cat\n2,b,dog\n3,b,cat\n", null);
    try testing.expectEqualStrings("dog", a.target_mode.binary.label);
    try testing.expectApproxEqAbs(@as(f64, 0.5), rowByLabel(feature(&a, "c"), "b").rate.?, 1e-12);
}

test "features rank by η², the section honours its limit, a 0/1 target is named by its value" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // `strong` decides y; `weak` is noise.
    const a = try analyzed(arena, "id,weak,strong,y\n0,a,p,1\n1,b,p,1\n2,a,q,0\n3,b,q,0\n4,a,p,1\n5,b,q,0\n", null);
    try testing.expectEqualStrings("strong", a.columns[a.target_rates[0].column].name);
    try testing.expectApproxEqAbs(@as(f64, 1), a.target_rates[0].eta2.?, 1e-12);
    try testing.expect(a.target_rates[1].eta2.? < 0.2);
    try testing.expectEqualStrings("1", a.target_mode.binary.label);
    var buf: std.Io.Writer.Allocating = .init(arena);
    try write(&buf.writer, &a, 1);
    try testing.expect(std.mem.find(u8, buf.written(), "weak") == null);
    try testing.expect(std.mem.find(u8, buf.written(), "1 more features") != null);
}

test "informative missing: flagged when missing rows differ in target, silent when random" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]bool{ true, false }) |informative| {
        var csv: std.ArrayList(u8) = .empty;
        try csv.appendSlice(arena, "id,x,y\n");
        for (0..4000) |i| {
            const missing = i % 5 == 0;
            // Informative: missing rows (i % 10 is 0 or 5) are all positive;
            // the rest (i % 10 in 1–4, 6–9) are 3 of 8 = 37.5% positive.
            // Random: everyone 50/50 by a pattern unrelated to `missing`.
            const y = if (informative) (if (missing) i % 10 < 8 else i % 10 < 4) else (i / 5) % 2 == 0;
            if (missing) try csv.print(arena, "{d},,{d}\n", .{ i, @intFromBool(y) }) else try csv.print(arena, "{d},{d},{d}\n", .{ i, i % 37, @intFromBool(y) });
        }
        const a = try analyzed(arena, csv.items, null);
        var n: usize = 0;
        for (a.findings.items) |f| n += @intFromBool(f.code == .informative_missing);
        try testing.expectEqual(@as(usize, @intFromBool(informative)), n);
        if (informative) for (a.findings.items) |f| if (f.code == .informative_missing)
            try testing.expect(std.mem.find(u8, f.msg, "are 100.0% 1, against 37.5% elsewhere") != null);
        // 20% missing is past the 5% line: a warning, not a note.
        var sev: ?an.Severity = null;
        for (a.findings.items) |f| if (f.code == .missing) {
            sev = f.sev;
        };
        try testing.expectEqual(an.Severity.warn, sev.?);
    }
}

test "informative missing: a large difference on few rows is not enough" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,y\n");
    // 40 missing rows at 60% vs 160 present at 45%: 0.3 standard deviations
    // apart, but z ≈ 1.7 — chance.
    for (0..200) |i| {
        const missing = i < 40;
        const y = if (missing) i % 10 < 6 else (i - 40) % 20 < 9;
        if (missing) try csv.print(arena, "{d},,{d}\n", .{ i, @intFromBool(y) }) else try csv.print(arena, "{d},{d},{d}\n", .{ i, i % 7, @intFromBool(y) });
    }
    const a = try analyzed(arena, csv.items, null);
    for (a.findings.items) |f| try testing.expect(f.code != .informative_missing);
}
