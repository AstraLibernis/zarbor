// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What each model relied on: the two measures every engine records for every table column
//! (`features.csv`, docs/runs.md), side by side.
//!
//! - `perm_drop`: the score lost when the column is shuffled on rows the model did not train
//!   on. In the record's own metric, so sizes compare only between models scored alike.
//! - `shap_mean_abs`: the mean size of the column's SHAP value on those rows, shown as the
//!   column's share of the model's total, because trees and networks measure it on different
//!   scales.
//!
//! A model's value is the mean over its records. A column a model's records do not have is
//! missing (NaN), never zero: zero would read as "had it and ignored it".

const std = @import("std");
const csv = @import("csv");
const record = @import("record");
const Pool = @import("zstrata").Pool;
const load = @import("load.zig");
const Allocator = std.mem.Allocator;

pub const Relied = struct {
    /// Table columns, the most relied on first (mean `perm_drop` over the models that have it).
    columns: [][]const u8,
    /// `[model][column]`, `Loaded.models` order; NaN: not in that model's records.
    perm_drop: [][]f64,
    /// The column's share of the model's total mean |SHAP|, 0 to 1.
    shap_share: [][]f64,
    /// The metric `perm_drop` is in, per model ("" when its index.csv does not say).
    metric: [][]const u8,
    /// False when the models' `perm_drop` are in different metrics.
    one_metric: bool,
};

const Sum = struct {
    perm: f64 = 0,
    perm_n: usize = 0,
    shap: f64 = 0,
    shap_n: usize = 0,
};

fn readTable(gpa: Allocator, io: std.Io, path: []const u8) !csv.Frame {
    const pool = try Pool.init(gpa, 1);
    defer pool.deinit();
    return csv.readCsv(gpa, io, pool, path, 4 << 30);
}

/// A cell as text, whichever kind its column was read as.
fn cellText(arena: Allocator, f: *const csv.Frame, c: usize, r: usize) !?[]const u8 {
    if (f.kinds[c] == .categorical) return record.text(f, c, r);
    const v = f.values[c][r];
    if (std.math.isNan(v)) return null;
    return try arena.print("{d}", .{v});
}

fn indexOf(list: []const []const u8, s: []const u8) ?usize {
    for (list, 0..) |x, i| if (std.mem.eql(u8, x, s)) return i;
    return null;
}

/// The metric of run `run_id` in the index.csv of its runs folder, or "".
fn metricOf(gpa: Allocator, arena: Allocator, io: std.Io, dir: []const u8) ![]const u8 {
    const runs = std.Io.Dir.path.dirname(dir) orelse return "";
    var index = readTable(gpa, io, try std.Io.Dir.path.join(arena, &.{ runs, "index.csv" })) catch return "";
    defer index.deinit();
    const c_id = index.columnIndex("run_id") orelse return "";
    const c_metric = index.columnIndex("metric") orelse return "";
    const run_id = std.Io.Dir.path.basename(dir);
    for (0..index.n_rows) |r| {
        const id = try cellText(arena, &index, c_id, r) orelse continue;
        if (std.mem.eql(u8, id, run_id)) return try arena.dupe(u8, try cellText(arena, &index, c_metric, r) orelse "");
    }
    return "";
}

/// Reads `features.csv` of every record of every model. A record without one adds nothing.
pub fn measure(gpa: Allocator, arena: Allocator, io: std.Io, l: *const load.Loaded) !Relied {
    var columns: std.ArrayList([]const u8) = .empty;
    // sums[model] grows with `columns`.
    const sums = try arena.alloc(std.ArrayList(Sum), l.models.len);
    for (sums) |*s| s.* = .empty;
    const metric = try arena.alloc([]const u8, l.models.len);

    for (l.models, sums, metric) |m, *model_sums, *model_metric| {
        model_metric.* = "";
        for (m.records.items) |dir| {
            if (model_metric.len == 0) model_metric.* = try metricOf(gpa, arena, io, dir);
            var f = readTable(gpa, io, try std.Io.Dir.path.join(arena, &.{ dir, "features.csv" })) catch continue;
            defer f.deinit();
            const c_col = f.columnIndex("column") orelse continue;
            const c_measure = f.columnIndex("measure") orelse continue;
            const c_value = f.columnIndex("value") orelse continue;
            if (f.kinds[c_value] != .numeric) continue;

            // This record's |SHAP| per column, to be turned into shares of its total.
            const shap = try arena.alloc(f64, f.n_rows);
            const shap_col = try arena.alloc(usize, f.n_rows);
            var n_shap: usize = 0;
            var shap_total: f64 = 0;
            for (0..f.n_rows) |r| {
                const what = try cellText(arena, &f, c_measure, r) orelse continue;
                const is_perm = std.mem.eql(u8, what, "perm_drop");
                if (!is_perm and !std.mem.eql(u8, what, "shap_mean_abs")) continue;
                const name = try cellText(arena, &f, c_col, r) orelse continue;
                const v: f64 = f.values[c_value][r];
                if (std.math.isNan(v)) continue;
                const ci = indexOf(columns.items, name) orelse blk: {
                    try columns.append(arena, try arena.dupe(u8, name));
                    break :blk columns.items.len - 1;
                };
                while (model_sums.items.len <= ci) try model_sums.append(arena, .{});
                if (is_perm) {
                    model_sums.items[ci].perm += v;
                    model_sums.items[ci].perm_n += 1;
                } else {
                    shap[n_shap] = v;
                    shap_col[n_shap] = ci;
                    n_shap += 1;
                    shap_total += v;
                }
            }
            if (shap_total > 0) for (shap[0..n_shap], shap_col[0..n_shap]) |v, ci| {
                model_sums.items[ci].shap += v / shap_total;
                model_sums.items[ci].shap_n += 1;
            };
        }
    }

    const nc = columns.items.len;
    const perm = try arena.alloc([]f64, l.models.len);
    const share = try arena.alloc([]f64, l.models.len);
    const rank = try arena.alloc(f64, nc);
    const rank_n = try arena.alloc(usize, nc);
    @memset(rank, 0);
    @memset(rank_n, 0);
    for (sums, perm, share) |s, *p, *sh| {
        p.* = try arena.alloc(f64, nc);
        sh.* = try arena.alloc(f64, nc);
        for (0..nc) |ci| {
            const x: Sum = if (ci < s.items.len) s.items[ci] else .{};
            p.*[ci] = if (x.perm_n == 0) std.math.nan(f64) else x.perm / @as(f64, @floatFromInt(x.perm_n));
            sh.*[ci] = if (x.shap_n == 0) std.math.nan(f64) else x.shap / @as(f64, @floatFromInt(x.shap_n));
            if (x.perm_n != 0) {
                rank[ci] += p.*[ci];
                rank_n[ci] += 1;
            }
        }
    }

    // The most relied on first: mean perm_drop over the models that have the column.
    const order = try arena.alloc(usize, nc);
    for (order, 0..) |*o, i| o.* = i;
    for (rank, rank_n) |*r, n| r.* = if (n == 0) -std.math.inf(f64) else r.* / @as(f64, @floatFromInt(n));
    std.mem.sort(usize, order, rank, struct {
        fn more(key: []f64, a: usize, b: usize) bool {
            return key[a] > key[b];
        }
    }.more);
    const sorted = try arena.alloc([]const u8, nc);
    for (order, sorted) |from, *to| to.* = columns.items[from];
    for (perm, share) |*p, *sh| {
        const p2 = try arena.alloc(f64, nc);
        const s2 = try arena.alloc(f64, nc);
        for (order, p2, s2) |from, *a, *b| {
            a.* = p.*[from];
            b.* = sh.*[from];
        }
        p.* = p2;
        sh.* = s2;
    }

    var one_metric = true;
    for (metric[1..]) |m| one_metric = one_metric and std.mem.eql(u8, m, metric[0]);
    return .{ .columns = sorted, .perm_drop = perm, .shap_share = share, .metric = metric, .one_metric = one_metric };
}

fn tableOf(out: *std.Io.Writer, l: *const load.Loaded, r: *const Relied, values: []const []f64, comptime fmt: []const u8, scale: f64) !void {
    try out.writeAll("| column |");
    for (l.models) |m| try out.print(" {s} |", .{m.name});
    try out.writeAll("\n| --- |");
    for (l.models) |_| try out.writeAll(" ---: |");
    try out.writeAll("\n");
    for (r.columns, 0..) |name, ci| {
        try out.print("| {s} |", .{name});
        for (values) |per_model| {
            if (std.math.isNan(per_model[ci])) try out.writeAll(" |") else try out.print(" " ++ fmt ++ " |", .{scale * per_model[ci]});
        }
        try out.writeAll("\n");
    }
}

pub fn write(out: *std.Io.Writer, l: *const load.Loaded, r: *const Relied) !void {
    if (r.columns.len == 0) {
        try out.writeAll("\n## What each model relied on\n\nNo record here has a features.csv with `perm_drop` or `shap_mean_abs`.\n");
        return;
    }
    try out.writeAll("\n## What each model relied on: score lost when a column is shuffled (points)\n\n");
    try tableOf(out, l, r, r.perm_drop, "{d:.2}", 100);
    try out.writeAll("\n## What each model relied on: the column's share of its mean |SHAP| (%)\n\n");
    try tableOf(out, l, r, r.shap_share, "{d:.1}", 100);
    try out.writeAll("\n- Both are measured on rows the model did not train on, and are the mean over the model's records. An empty cell: that model's records do not have the column.\n- Shuffling says what the model needs; SHAP says what moves its answers. A column high in SHAP and near zero when shuffled is memorised, not learned.\n");
    if (r.one_metric) {
        if (r.metric[0].len != 0) try out.print("- The score shuffled is {s} for every model, so the sizes compare.\n", .{r.metric[0]});
    } else {
        try out.writeAll("- The shuffled score is not the same measure for every model (");
        for (l.models, r.metric, 0..) |m, metric, i| try out.print("{s}{s}: {s}", .{ if (i == 0) "" else "; ", m.name, if (metric.len == 0) "not recorded" else metric });
        try out.writeAll("): compare the order of the columns, not the sizes.\n");
    }
}

const testing = std.testing;

test "a model's value is the mean over its records; a column one engine lacks is missing, not zero" {
    var f = try load.Fixture.init();
    defer f.deinit();
    const arena = f.arena_state.allocator();
    const rows = &load.Fixture.four_rows;
    _ = try f.record_("t1", "trees", "aa", 1, &.{}, rows);
    _ = try f.record_("n1", "net", "aa", 1, &.{.{ "seed", "1" }}, rows);
    _ = try f.record_("n2", "net", "aa", 1, &.{.{ "seed", "2" }}, rows);
    const head = record.headers.features ++ "\n";
    // Trees: Age and Fare; `gain` is not a shared measure and is left out.
    try f.file("t1", "features.csv", head ++ "t1,Age,Age,perm_drop,0.02,,out\nt1,Fare,Fare,perm_drop,0.10,,out\nt1,Age,Age,shap_mean_abs,1,,out\nt1,Fare,Fare,shap_mean_abs,3,,out\nt1,Age,Age,gain,99,,in\n");
    // The network: Age in both records (0.04 and 0.08), Deck in one; no Fare at all.
    try f.file("n1", "features.csv", head ++ "n1,Age,Age,perm_drop,0.04,,out\nn1,Deck,Deck,perm_drop,0.30,,out\nn1,Age,Age,shap_mean_abs,2,,out\nn1,Deck,Deck,shap_mean_abs,2,,out\nn1,Age,(column),w1_abs,7,,in\n");
    try f.file("n2", "features.csv", head ++ "n2,Age,Age,perm_drop,0.08,,out\nn2,Age,Age,shap_mean_abs,5,,out\n");
    try f.file("", "index.csv", record.index_header ++ "\nt1,trees,,,,,,accuracy,,,,,\nn1,net,,,,,,accuracy,,,,,\nn2,net,,,,,,accuracy,,,,,\n");

    var problem: load.Problem = .{};
    const l = try load.load(testing.allocator, arena, testing.io, &.{try std.Io.Dir.path.join(arena, &.{ f.base, "runs" })}, &problem);
    const r = try measure(testing.allocator, arena, testing.io, &l);

    // Deck 0.30 (network only), Fare 0.10 (trees only), Age (0.02 + 0.06) / 2 = 0.04.
    try testing.expectEqual(3, r.columns.len);
    try testing.expectEqualStrings("Deck", r.columns[0]);
    try testing.expectEqualStrings("Fare", r.columns[1]);
    try testing.expectEqualStrings("Age", r.columns[2]);
    const net: usize = if (std.mem.eql(u8, l.models[0].name, "net")) 0 else 1;
    const trees = 1 - net;
    try testing.expect(std.math.isNan(r.perm_drop[trees][0])); // trees have no Deck
    try testing.expect(std.math.isNan(r.perm_drop[net][1])); // the network has no Fare
    try testing.expect(std.math.isNan(r.shap_share[net][1]));
    try testing.expectApproxEqAbs(0.02, r.perm_drop[trees][2], 1e-7);
    try testing.expectApproxEqAbs(0.06, r.perm_drop[net][2], 1e-7); // the mean of 0.04 and 0.08
    try testing.expectApproxEqAbs(0.30, r.perm_drop[net][0], 1e-7); // one record has it: its value
    try testing.expectApproxEqAbs(0.25, r.shap_share[trees][2], 1e-7); // 1 of 1 + 3
    try testing.expectApproxEqAbs(0.75, r.shap_share[net][2], 1e-7); // the mean of 2/4 and 5/5
    try testing.expect(r.one_metric);
    try testing.expectEqualStrings("accuracy", r.metric[0]);

    var text: std.Io.Writer.Allocating = .init(arena);
    try write(&text.writer, &l, &r);
    // Fare: a number for the trees, an empty cell for the network (whichever comes first).
    const fare = if (trees == 0) "| Fare | 10.00 | |" else "| Fare | | 10.00 |";
    try testing.expect(std.mem.find(u8, text.written(), fare) != null);
    try testing.expect(std.mem.find(u8, text.written(), "accuracy for every model") != null);
}
