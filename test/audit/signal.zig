// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/signal.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const min_rows = @import("audit").signal.min_rows;
const an = @import("audit").analyze;
const strong = @import("audit").signal.strong;
const leak_min = @import("audit").signal.leak_min;
const leak_z = @import("audit").signal.leak_z;
const Score = @import("audit").signal.Score;
const Task = @import("audit").signal.Task;
const fold = @import("audit").signal.fold;
const PredGroup = @import("audit").signal.PredGroup;
const aucFromGroups = @import("audit").signal.aucFromGroups;
const isLeak = @import("audit").signal.isLeak;
const nameOf = @import("audit").signal.nameOf;
const tbl = @import("audit").table;

const testing = std.testing;

fn analyzed(arena: std.mem.Allocator, csv: []const u8) !an.Analysis {
    var tables = [_]tbl.Table{try tbl.parse(arena, .train, "train", csv)};
    return an.analyze(arena, try arena.dupe(tbl.Table, &tables), .{ .target = "y", .shift_warn = 1 });
}

fn scoreOf(a: *const an.Analysis, name: []const u8) Score {
    for (a.signal) |s| if (std.mem.eql(u8, nameOf(a, s), name)) return s;
    unreachable; // zsnag:ok test helper: the fixture has the column
}

/// Deterministic noise in [0, 1).
fn noise(i: usize, salt: u64) f64 {
    var h = std.hash.Wyhash.init(salt);
    h.update(std.mem.asBytes(&i));
    return @as(f64, @floatFromInt(h.final() >> 11)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
}

test "AUC from groups: perfect, inverse, ties, chance" {
    const P = PredGroup;
    try testing.expectEqual(@as(f64, 1), aucFromGroups(&[_]P{ .{ .p = 0, .pos = 0, .neg = 5 }, .{ .p = 1, .pos = 5, .neg = 0 } }));
    try testing.expectEqual(@as(f64, 0), aucFromGroups(&[_]P{ .{ .p = 0, .pos = 5, .neg = 0 }, .{ .p = 1, .pos = 0, .neg = 5 } }));
    try testing.expectEqual(@as(f64, 0.5), aucFromGroups(&[_]P{.{ .p = 0.3, .pos = 4, .neg = 6 }}));
    // Two groups with equal predictions are one tie group.
    try testing.expectEqual(@as(f64, 0.5), aucFromGroups(&[_]P{ .{ .p = 0.3, .pos = 4, .neg = 0 }, .{ .p = 0.3, .pos = 0, .neg = 6 } }));
    // Positives: one beats both negatives below it and ties the one beside
    // it (2.5), one beats all three (3): (2.5 + 3) / (2 pos · 3 neg).
    try testing.expectApproxEqAbs(@as(f64, 5.5 / 6.0), aucFromGroups(&[_]P{ .{ .p = 0, .pos = 0, .neg = 2 }, .{ .p = 1, .pos = 1, .neg = 1 }, .{ .p = 2, .pos = 1, .neg = 0 } }), 1e-12);
}

test "binary: a deciding feature scores ~1, noise ~0, ranked first; strong-feature warning" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,noise,decides,y\n");
    for (0..4000) |i| {
        const d = noise(i, 1) < 0.5;
        try csv.print(arena, "{d},{d:.6},{s},{d}\n", .{ i, noise(i, 2), if (d) "p" else "q", @intFromBool(d) });
    }
    const a = try analyzed(arena, csv.items);
    try testing.expectEqual(Task.binary, a.signal_task);
    try testing.expectEqualStrings("decides", nameOf(&a, a.signal[0]));
    try testing.expectApproxEqAbs(@as(f64, 1), scoreOf(&a, "decides").power, 1e-9);
    try testing.expect(scoreOf(&a, "noise").power < 0.05);
    try testing.expect(a.has(.signal));
    try testing.expect(!a.has(.leak));
}

test "leaks: target sorted by id is caught on id, row position and autocorrelation; shuffled is not" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]bool{ true, false }) |sorted| {
        var csv: std.ArrayList(u8) = .empty;
        try csv.appendSlice(arena, "id,x,y\n");
        for (0..4000) |i| {
            // Sorted: the first 40% are 1. Shuffled: noise, same base rate.
            const y = if (sorted) i < 1600 else noise(i, 3) < 0.4;
            try csv.print(arena, "{d},{d:.6},{d}\n", .{ i, noise(i, 4), @intFromBool(y) });
        }
        const a = try analyzed(arena, csv.items);
        var leaks: usize = 0;
        for (a.findings.items) |f| leaks += @intFromBool(f.code == .leak);
        if (sorted) {
            try testing.expect(isLeak(scoreOf(&a, "id")));
            try testing.expect(isLeak(scoreOf(&a, "row position")));
            try testing.expect(a.order.?.z >= leak_z);
            try testing.expectEqual(@as(usize, 3), leaks);
        } else {
            try testing.expectEqual(@as(usize, 0), leaks);
            try testing.expect(scoreOf(&a, "id").power < leak_min);
        }
    }
}

test "regression: out-of-fold R² near the true share of explained variance" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,g,y\n");
    // y = group effect (±1) + uniform noise of variance 1/3·(√3)²/… :
    // noise ∈ [−√3, √3) has variance 1, effect variance 1 → R² ≈ 0.5.
    for (0..8000) |i| {
        const g = noise(i, 5) < 0.5;
        const e = (noise(i, 6) * 2 - 1) * @sqrt(3.0);
        // +10: a target far from zero, so Σy² and the total sum of squares
        // differ and R² must use the latter.
        try csv.print(arena, "{d},{s},{d:.6}\n", .{ i, if (g) "a" else "b", 10 + (if (g) @as(f64, 1) else -1) + e });
    }
    const a = try analyzed(arena, csv.items);
    try testing.expectEqual(Task.regression, a.signal_task);
    try testing.expectApproxEqAbs(@as(f64, 0.5), scoreOf(&a, "g").power, 0.03);
}

test "multiclass: accuracy gain over the majority class" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,f,junk,pairs,y\n");
    // f names the class exactly; junk is unrelated; pairs has a level per
    // two rows, which scored in-fold would look predictive.
    const classes = [_][]const u8{ "lo", "mid", "hi" };
    for (0..3000) |i| {
        const k: usize = @trunc(noise(i, 7) * 3);
        try csv.print(arena, "{d},f{d},j{d},p{d},{s}\n", .{ i, k, @as(usize, @trunc(noise(i, 8) * 5)), i / 2, classes[k] });
    }
    const a = try analyzed(arena, csv.items);
    try testing.expectEqual(Task.multiclass, a.signal_task);
    try testing.expectApproxEqAbs(@as(f64, 1), scoreOf(&a, "f").power, 1e-9);
    try testing.expect(scoreOf(&a, "junk").power < 0.05);
    try testing.expect(scoreOf(&a, "pairs").power < 0.05);
}

test "isLeak: large enough and beyond chance, both" {
    try testing.expect(isLeak(.{ .subject = .id, .column = 0, .power = 0.05, .z = 6 }));
    try testing.expect(!isLeak(.{ .subject = .id, .column = 0, .power = 0.05, .z = 2 }));
    try testing.expect(!isLeak(.{ .subject = .id, .column = 0, .power = 0.005, .z = 10 }));
    try testing.expect(isLeak(.{ .subject = .order, .column = null, .power = 0.05 }));
}

test "M1's tables follow this ranking" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,weak,many,strong,y\n");
    // `many` has a level per 2 rows: in-sample η² is high, out-of-fold
    // power is ~0. `strong` decides y 90% of the time.
    for (0..2000) |i| {
        const y = noise(i, 9) < 0.5;
        const s = if (noise(i, 10) < 0.9) y else !y;
        try csv.print(arena, "{d},{s},m{d},{s},{d}\n", .{ i, if (noise(i, 11) < 0.5) "a" else "b", i / 2, if (s) "s1" else "s0", @intFromBool(y) });
    }
    const a = try analyzed(arena, csv.items);
    try testing.expectEqualStrings("strong", a.columns[a.target_rates[0].column].name);
    try testing.expect(scoreOf(&a, "many").power < 0.1);
}

test "too few labelled rows: scores computed, nothing reported" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,y\n");
    for (0..min_rows - 1) |i| try csv.print(arena, "{d},{s},{d}\n", .{ i, if (i < 50) "a" else "b", @intFromBool(i < 50) });
    const a = try analyzed(arena, csv.items);
    try testing.expect(scoreOf(&a, "x").power > 0.9);
    try testing.expect(!a.has(.signal) and !a.has(.leak));
}
