// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The two fast paths added on 2026-11-19 must decide exactly what the code they shortcut
//! decides: the two-pass split scan against the one-by-one scan, and the one-compare tree walk
//! against `predictBinned`.

const std = @import("std");
const data = @import("../data.zig");
const hist = @import("../hist.zig");
const split = @import("../split.zig");
const tree = @import("../tree.zig");
const config = @import("../config.zig");
const booster = @import("../booster.zig");
const Pool = @import("../pool.zig").Pool;
const fromBins = @import("split_test.zig").fromBins;

const testing = std.testing;

fn expectSameSplit(want: split.Split, got: split.Split) !void {
    try testing.expectEqual(want.feature, got.feature);
    try testing.expectEqual(want.threshold, got.threshold);
    try testing.expectEqual(want.missing_left, got.missing_left);
    try testing.expectEqual(want.is_cat, got.is_cat);
    // Bit for bit, not merely close: the trees must not change.
    try testing.expectEqual(@as(u64, @bitCast(want.gain)), @as(u64, @bitCast(got.gain)));
    inline for (.{ "g", "h", "n" }) |f| {
        try testing.expectEqual(@as(u64, @bitCast(@field(want.left, f))), @as(u64, @bitCast(@field(got.left, f))));
        try testing.expectEqual(@as(u64, @bitCast(@field(want.right, f))), @as(u64, @bitCast(@field(got.right, f))));
    }
}

test "the two-pass split scan picks the one-by-one scan's split, bit for bit" {
    const gpa = testing.allocator;
    // Bin counts on both sides of every boundary the scan has: one lane group, a partial one,
    // the most it holds (258 = 256 thresholds + missing + last), and past that (falls back).
    const n_bins = [_]u16{ 3, 4, 9, 10, 11, 17, 18, 64, 255, 256, 257, 258, 259, 300 };
    const n_features = n_bins.len;
    const one_row = [_]u8{1};
    var cols: [n_features][]const u8 = undefined;
    for (&cols) |*c| c.* = &one_row;
    var ds = try fromBins(gpa, &cols, &n_bins, &.{0});
    defer ds.deinit();
    var bank = try hist.Bank.init(gpa, n_features, &n_bins);
    defer bank.deinit();
    const h = try gpa.alloc(hist.Bin, bank.slotLen());
    defer gpa.free(h);
    var features: [n_features]u32 = undefined;
    for (&features, 0..) |*f, i| f.* = @intCast(i);

    var prng: std.Random.DefaultPrng = .init(0x5ca9);
    const r = prng.random();
    var winners_two_pass: usize = 0;
    for (0..60) |round| {
        // A node of `rows` rows dropped into every feature's bins. Odd features have missing
        // rows (bin 0); a few rounds make whole-number gradients so equal gains (ties) occur.
        const rows: usize = if (round % 3 == 0) 40 else 3000;
        @memset(h, .{});
        var total: hist.Bin = .{};
        for (0..rows) |_| {
            const g: f64 = if (round % 5 == 0) @floatFromInt(r.intRangeAtMost(i32, -2, 2)) else r.floatNorm(f64);
            const hh: f64 = if (round % 5 == 0) 1 else r.float(f64) * 0.25;
            const cell: hist.Bin = .{ .g = g, .h = hh, .n = 1 };
            total = total.add(cell);
            for (0..n_features) |f| {
                const sl = bank.featureSlice(h, f);
                const lowest: u16 = if (f % 2 == 1 and round % 2 == 0) 0 else 1;
                // Skewed so some bins stay empty and some hold most rows.
                const b = lowest + (r.uintLessThan(u16, n_bins[f] - lowest) * r.uintLessThan(u16, 4)) / 3;
                sl[b] = sl[b].add(cell);
            }
        }
        const params = [_]split.SplitParams{
            .{ .lambda = 1, .alpha = 0, .min_split_gain = 0, .min_child_weight = 1, .min_child_samples = 20, .max_delta_step = 0 },
            // Nothing held back: empty children and 0 / 0 scores are in play.
            .{ .lambda = 0, .alpha = 0, .min_split_gain = 0, .min_child_weight = 0, .min_child_samples = 0, .max_delta_step = 0 },
            .{ .lambda = 3, .alpha = 0, .min_split_gain = 0.5, .min_child_weight = 0.1, .min_child_samples = 1, .max_delta_step = 0 },
            // These two take the one-by-one scan in both calls; they must still agree.
            .{ .lambda = 1, .alpha = 0.5, .min_split_gain = 0, .min_child_weight = 1, .min_child_samples = 5, .max_delta_step = 0 },
            .{ .lambda = 1, .alpha = 0, .min_split_gain = 0, .min_child_weight = 1, .min_child_samples = 5, .max_delta_step = 0.7 },
        };
        for (params) |p| {
            const want = split.bestSplitOneByOne(&bank, h, &ds, &features, total, p);
            const got = split.bestSplit(&bank, h, &ds, &features, total, p);
            try expectSameSplit(want, got);
            // Each feature alone too, so a later feature's win cannot hide an earlier mistake.
            for (features) |f| {
                const one = [_]u32{f};
                const w1 = split.bestSplitOneByOne(&bank, h, &ds, &one, total, p);
                try expectSameSplit(w1, split.bestSplit(&bank, h, &ds, &one, total, p));
                if (w1.valid() and p.alpha == 0 and p.max_delta_step == 0 and n_bins[f] <= 258) winners_two_pass += 1;
            }
        }
    }
    // The comparison would pass vacuously if nothing ever split.
    try testing.expect(winners_two_pass > 500);
}

fn leaf(w: f32) tree.Node {
    return .{ .is_leaf = true, .weight = w };
}

fn splitOn(f: u32, t: u16, missing_left: bool, l: u32, r: u32) tree.Node {
    return .{ .feature = f, .threshold = t, .missing_left = missing_left, .is_leaf = false, .left = l, .right = r };
}

test "the one-compare tree walk lands where predictBinned lands, for every bin and missing side" {
    const gpa = testing.allocator;
    // Two features, every bin 0..5 of each crossed.
    var c0: [36]u8 = undefined;
    var c1: [36]u8 = undefined;
    for (0..36) |i| {
        c0[i] = @intCast(i / 6);
        c1[i] = @intCast(i % 6);
    }
    const labels: [36]f32 = @splat(0);
    var ds = try fromBins(gpa, &.{ &c0, &c1 }, &.{ 6, 6 }, &labels);
    defer ds.deinit();

    // Every threshold with missing on either side, a missing-vs-present root, uneven depth.
    for ([_]bool{ true, false }) |ml_root| for ([_]bool{ true, false }) |ml_child| {
        for (0..6) |thr_root| for (1..5) |thr_child| {
            if (thr_root == 0 and !ml_root) continue; // never produced: see `isPlain`
            var nodes = [_]tree.Node{
                splitOn(0, @intCast(thr_root), ml_root, 1, 2),
                leaf(1),
                splitOn(1, @intCast(thr_child), ml_child, 3, 4),
                leaf(10),
                splitOn(0, 4, !ml_child, 5, 6),
                leaf(100),
                leaf(1000),
            };
            const t = tree.Tree{ .nodes = &nodes };
            try testing.expect(t.isPlain());
            var got: [36]f32 = @splat(0.5);
            t.addPredictions(&ds, 0, 36, &got, 1);
            for (0..36) |row| {
                try testing.expectEqual(t.predictBinned(&ds, row), t.predictPlain(&ds, row));
                try testing.expectEqual(0.5 + t.predictBinned(&ds, row), got[row]);
            }
            // A stride, a row offset and a count that stops early.
            var wide: [80]f32 = @splat(0);
            t.addPredictions(&ds, 5, 20, wide[1..], 3);
            for (0..80) |i| {
                const want: f32 = if (i >= 1 and (i - 1) % 3 == 0 and (i - 1) / 3 < 20) t.predictBinned(&ds, 5 + (i - 1) / 3) else 0;
                try testing.expectEqual(want, wide[i]);
            }
        };
    };
}

test "trees the one-compare walk cannot express are not called plain, and still predict right" {
    const gpa = testing.allocator;
    const c0 = [_]u8{ 0, 1, 2, 3 };
    const labels: [4]f32 = @splat(0);
    var ds = try fromBins(gpa, &.{&c0}, &.{4}, &labels);
    defer ds.deinit();

    // Bin 0 right and nothing else left: `(bin - 1) <= (0 - 1)` would send everything left.
    var odd = [_]tree.Node{ splitOn(0, 0, false, 1, 2), leaf(1), leaf(2) };
    const t_odd = tree.Tree{ .nodes = &odd };
    try testing.expect(!t_odd.isPlain());
    var out: [4]f32 = @splat(0);
    t_odd.addPredictions(&ds, 0, 4, &out, 1);
    for (0..4) |row| try testing.expectEqual(t_odd.predictBinned(&ds, row), out[row]);

    // A categorical split.
    var cat = [_]tree.Node{ splitOn(0, 1, true, 1, 2), leaf(1), leaf(2) };
    cat[0].is_cat = true;
    cat[0].n_cat = 1;
    var ids = [_]data.BinIdx{2};
    const t_cat = tree.Tree{ .nodes = &cat, .cat_ids = &ids };
    try testing.expect(!t_cat.isPlain());
    out = @splat(0);
    t_cat.addPredictions(&ds, 0, 4, &out, 1);
    for (0..4) |row| try testing.expectEqual(t_cat.predictBinned(&ds, row), out[row]);
}

test "a trained model predicts the same through the range walk as row by row (1, 3, 16 threads)" {
    const gpa = testing.allocator;
    const n = 4000;
    var prng: std.Random.DefaultPrng = .init(21);
    const r = prng.random();
    var cols: [4][n]u8 = undefined;
    var y: [n]f32 = undefined;
    for (0..n) |i| {
        // About one value in eight missing, so both default directions get learned.
        for (&cols) |*c| c[i] = if (r.uintLessThan(u8, 8) == 0) 0 else r.intRangeAtMost(u8, 1, 30);
        const s: i32 = @as(i32, cols[0][i]) - @as(i32, cols[1][i]) + (if (cols[2][i] == 0) @as(i32, 12) else 0);
        y[i] = if (s + r.intRangeAtMost(i32, -6, 6) > 3) 1 else 0;
    }
    var ds = try fromBins(gpa, &.{ &cols[0], &cols[1], &cols[2], &cols[3] }, &.{ 31, 31, 31, 31 }, &y);
    defer ds.deinit();
    for ([_]u32{ 1, 3, 16 }) |threads| {
        const pool = try Pool.init(gpa, threads);
        defer pool.deinit();
        var res = try booster.train(gpa, pool, &ds, null, config.Config.from(.{ .n_rounds = 12, .max_depth = 5, .verbose_eval = 0 }).gbdt, null);
        defer res.model.deinit();
        const got = try gpa.alloc(f32, n);
        defer gpa.free(got);
        res.model.predictRaw(pool, &ds, got);
        var plain: usize = 0;
        var missing_right: usize = 0;
        for (res.model.trees.items) |t| {
            if (t.isPlain()) plain += 1;
            for (t.nodes) |nd| {
                if (!nd.is_leaf and !nd.missing_left) missing_right += 1;
            }
        }
        // The fast walk really ran, on trees that send missing both ways.
        try testing.expectEqual(res.model.trees.items.len, plain);
        try testing.expect(missing_right > 0);
        for (0..n) |row| {
            var want: f32 = res.model.base_score;
            for (res.model.trees.items) |t| want += t.predictBinned(&ds, row);
            try testing.expectEqual(want, got[row]);
        }
    }
}
