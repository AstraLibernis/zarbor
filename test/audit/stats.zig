// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/stats.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const hist_bins = @import("audit").stats.hist_bins;
const moments = @import("audit").stats.moments;
const imbalance = @import("audit").stats.imbalance;
const monotonic = @import("audit").stats.monotonic;
const lag1 = @import("audit").stats.lag1;
const histogram = @import("audit").stats.histogram;
const statsOf = @import("audit").stats.statsOf;
const tbl = @import("audit").table;

const testing = std.testing;

test "moments against pandas' formulas by hand" {
    // x = 1, 2, 3, 4, 10: mean 4, deviations −3 −2 −1 0 6.
    // m2 = 50/5 = 10, m3 = (−27 −8 −1 +216)/5 = 36, m4 = (81+16+1+1296)/5 = 278.8
    // g1 = 36 / 10^1.5, G1 = √(5·4)/3 · g1; g2 = 278.8/100 − 3,
    // G2 = 4/(3·2) · (6·g2 + 6).
    const m = moments(&.{ 1, 2, 3, 4, 10 });
    const g1 = 36.0 / std.math.pow(f64, 10, 1.5);
    try testing.expectApproxEqAbs(@as(f64, 4), m.mean, 1e-12);
    try testing.expectApproxEqAbs(@sqrt(50.0 / 4.0), m.sd, 1e-12);
    try testing.expectApproxEqAbs(@sqrt(20.0) / 3.0 * g1, m.skew, 1e-12);
    try testing.expectApproxEqAbs(4.0 / 6.0 * (6 * (2.788 - 3) + 6), m.kurtosis, 1e-9);
    // Symmetric: no skew.
    try testing.expectApproxEqAbs(@as(f64, 0), moments(&.{ 1, 2, 3, 4, 5 }).skew, 1e-12);
}

test "imbalance: even 0, one level 0, dominated near 1" {
    try testing.expectApproxEqAbs(@as(f64, 0), imbalance(&.{ 50, 50, 50 }), 1e-12);
    try testing.expectEqual(@as(f64, 0), imbalance(&.{ 100, 0 }));
    try testing.expect(imbalance(&.{ 990, 5, 5 }) > 0.9);
    // A level with no rows does not count: two even levels are balanced.
    try testing.expectApproxEqAbs(@as(f64, 0), imbalance(&.{ 50, 50, 0 }), 1e-12);
}

test "monotonic coding and lag-1" {
    const nan = std.math.nan(f64);
    try testing.expectEqual(@as(i8, 2), monotonic(&.{ 1, nan, 2, 3 }));
    try testing.expectEqual(@as(i8, 1), monotonic(&.{ 1, 1, 2 }));
    try testing.expectEqual(@as(i8, -2), monotonic(&.{ 3, 2, 1 }));
    try testing.expectEqual(@as(i8, 0), monotonic(&.{ 1, 3, 2 }));
    try testing.expectEqual(@as(i8, 0), monotonic(&.{ 5, 5, 5 }));
    // Alternating: lag-1 strongly negative.
    try testing.expect(lag1(&.{ 1, -1, 1, -1, 1, -1, 1, -1 }).r < -0.8);
}

fn analyzed(arena: std.mem.Allocator, csv: []const u8) !an.Analysis {
    var tables = [_]tbl.Table{try tbl.parse(arena, .train, "train", csv)};
    return an.analyze(arena, try arena.dupe(tbl.Table, &tables), .{ .target = "y", .shift_warn = 1, .adversarial = false });
}

fn has(a: *const an.Analysis, code: an.Code, column: []const u8) bool {
    for (a.findings.items) |f| if (f.code == code) if (f.column) |c| if (std.mem.eql(u8, c, column)) return true;
    return false;
}

test "findings: sorted column, skew, zero-inflation, imbalance, grouped rows — and none on a plain column" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,stamp,heavy,mostly0,rare,group,plain,phase,mild,y\n");
    for (0..1000) |i| {
        const heavy = std.math.pow(f64, 1.01, @floatFromInt((i * 7919) % 1000)); // long right tail
        const mostly0: usize = if ((i * 31) % 10 < 7) 0 else (i * 13) % 50 + 1;
        const rare = if ((i * 17) % 100 < 97) "common" else if ((i * 17) % 100 < 99) "a" else "b";
        const group = i / 100; // runs of 100
        const plain = (i * 7919) % 1009;
        // phase: 0–3 in four blocks — a discrete column the file is sorted by.
        // mild: runs of three (aaabbb…): same-level neighbours 67% against
        // 50% by chance — real (z ≈ 10) but below the 20-point floor.
        const mild = if ((i / 3) % 2 == 0) "a" else "b";
        try csv.print(arena, "{d},{d},{d:.4},{d},{s},g{d},{d},{d},{s},{d}\n", .{ i, 5000 + i, heavy, mostly0, rare, group, plain, i / 250, mild, i % 2 });
    }
    const a = try analyzed(arena, csv.items);
    try testing.expect(has(&a, .order, "stamp"));
    try testing.expect(has(&a, .skew, "heavy"));
    try testing.expect(has(&a, .skew, "mostly0"));
    try testing.expect(has(&a, .imbalance, "rare"));
    try testing.expect(has(&a, .order, "group"));
    try testing.expect(!has(&a, .order, "plain") and !has(&a, .skew, "plain"));
    // Sorted by `phase`: a warning, not just the lag-1 note.
    var phase_warned = false;
    for (a.findings.items) |f| if (f.code == .order and f.sev == .warn) if (f.column) |c| {
        phase_warned = phase_warned or std.mem.eql(u8, c, "phase");
    };
    try testing.expect(phase_warned);
    try testing.expect(!has(&a, .order, "mild"));
    // The id is monotonic too, by nature: never reported.
    try testing.expect(!has(&a, .order, "id"));
}

test "histogram: equal width, every value counted, discrete per value" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,x,r,y\n");
    for (0..320) |i| try csv.print(arena, "{d},{d},{d},{d}\n", .{ i, i % 160, i % 3, i % 2 });
    const a = try analyzed(arena, csv.items);
    const x = statsOf(&a, 1).?;
    try testing.expectEqual(@as(usize, hist_bins), x.hist.len);
    var total: usize = 0;
    for (x.hist) |k| total += k;
    try testing.expectEqual(@as(usize, 320), total);
    try testing.expectEqual(@as(usize, 20), x.hist[0]); // 0–9, twice
    const r = statsOf(&a, 2).?;
    try testing.expectEqualSlices(usize, &.{ 107, 107, 106 }, r.hist);
}
