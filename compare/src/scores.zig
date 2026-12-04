// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The scores table: every model's share of right answers out of fold, per fold seed (the mean
//! of its starts), with the mean and range over the fold seeds, and the noise floor: the
//! widest range of one model. A gap between two models smaller than that is not a difference.

const std = @import("std");
const metric = @import("metric");
const load = @import("load.zig");
const Allocator = std.mem.Allocator;

pub const Row = struct {
    model: *const load.Model,
    /// Share right per fold seed (`Scores.seeds` order), the mean of the starts; NaN: no record.
    per_seed: []f64,
    /// Fewest and most starts under one fold seed.
    starts_least: usize,
    starts_most: usize,
    mean: f64,
    /// Highest minus lowest fold seed; 0 with one fold seed.
    range: f64,
    auc: f64,
    logloss: f64,
    /// An earlier row (in `Scores.rows`) that predicted every row alike.
    same_as: ?usize = null,
};

pub const Scores = struct {
    seeds: []u64,
    /// Best mean first.
    rows: []Row,
    /// The widest range of one model with at least two fold seeds, and that row; null with
    /// one fold seed everywhere.
    noise: ?f64,
    noise_row: usize,
};

/// The share of rows whose prediction is on the answer's side of one half.
pub fn shareRight(pred: []const f32, truth: []const f32) f64 {
    return 1 - metric.errorRate(pred, truth, &.{}, 0.5);
}

pub fn measure(gpa: Allocator, arena: Allocator, l: *const load.Loaded) !Scores {
    const seeds = try arena.alloc(u64, l.folds.len);
    for (l.folds, seeds) |f, *s| s.* = f.seed;
    const rows = try arena.alloc(Row, l.models.len);
    for (l.models, rows) |*m, *row| {
        const per_seed = try arena.alloc(f64, seeds.len);
        var sum: f64 = 0;
        var auc: f64 = 0;
        var ll: f64 = 0;
        var have: usize = 0;
        var lo = std.math.inf(f64);
        var hi = -std.math.inf(f64);
        var least: usize = std.math.maxInt(usize);
        var most: usize = 0;
        for (seeds, per_seed) |seed, *cell| {
            const sr = m.of(seed) orelse {
                cell.* = std.math.nan(f64);
                continue;
            };
            const k: f64 = @floatFromInt(sr.starts.items.len);
            var right: f64 = 0;
            for (sr.starts.items) |st| {
                right += shareRight(st.pred, l.truth);
                auc += try metric.auc(gpa, st.pred, l.truth) / k;
                ll += metric.loglossProb(st.pred, l.truth) / k;
            }
            cell.* = right / k;
            sum += cell.*;
            have += 1;
            lo = @min(lo, cell.*);
            hi = @max(hi, cell.*);
            least = @min(least, sr.starts.items.len);
            most = @max(most, sr.starts.items.len);
        }
        const h: f64 = @floatFromInt(have);
        row.* = .{ .model = m, .per_seed = per_seed, .starts_least = least, .starts_most = most, .mean = sum / h, .range = hi - lo, .auc = auc / h, .logloss = ll / h };
    }
    std.mem.sort(Row, rows, {}, struct {
        fn better(_: void, a: Row, b: Row) bool {
            return a.mean > b.mean;
        }
    }.better);
    var noise: ?f64 = null;
    var noise_row: usize = 0;
    for (rows, 0..) |*row, i| {
        for (rows[0..i], 0..) |earlier, j| if (load.samePredictions(earlier.model, row.model)) {
            row.same_as = j;
            break;
        };
        if (row.model.seeds.items.len >= 2 and (noise == null or row.range > noise.?)) {
            noise = row.range;
            noise_row = i;
        }
    }
    return .{ .seeds = seeds, .rows = rows, .noise = noise, .noise_row = noise_row };
}

pub fn write(out: *std.Io.Writer, l: *const load.Loaded, s: *const Scores) !void {
    var n_records: usize = 0;
    for (l.models) |m| n_records += m.records.items.len;
    try out.print("# Compare: {s}, answer {s}\n\n{d} rows (sha256 {s}); {d} models from {d} records. Every model has the same rows, the same answers and, under each fold seed, the same fold for every row.\n\n", .{ l.data, l.label, l.n_rows, l.sha256[0..@min(8, l.sha256.len)], l.models.len, n_records });

    try out.writeAll("## Right out of fold (%)\n\n| model |");
    for (s.seeds) |seed| try out.print(" seed {d} |", .{seed});
    try out.writeAll(" mean | below the best | range | starts | AUC | log loss | seconds |\n| --- |");
    for (0..s.seeds.len + 7) |_| try out.writeAll(" ---: |");
    try out.writeAll("\n");
    for (s.rows, 0..) |row, i| {
        try out.print("| {s} |", .{row.model.name});
        for (row.per_seed) |v| {
            if (std.math.isNan(v)) try out.writeAll(" |") else try out.print(" {d:.2} |", .{100 * v});
        }
        try out.print(" {d:.2} |", .{100 * row.mean});
        const gap = s.rows[0].mean - row.mean;
        // Bold: a gap above the noise floor, the only kind that counts.
        if (i == 0) try out.writeAll(" |") else if (s.noise != null and gap > s.noise.?) try out.print(" **{d:.2}** |", .{100 * gap}) else try out.print(" {d:.2} |", .{100 * gap});
        try out.print(" {d:.2} | ", .{100 * row.range});
        if (row.starts_least == row.starts_most) try out.print("{d}", .{row.starts_most}) else try out.print("{d}-{d}", .{ row.starts_least, row.starts_most });
        try out.print(" | {d:.4} | {d:.4} | {d:.1} |\n", .{ row.auc, row.logloss, row.model.seconds });
    }

    try out.writeAll("\n");
    if (s.noise) |noise| {
        try out.print("- Noise floor: **{d:.2} points**, the widest range of one model over the fold seeds ({s}). A gap between two means smaller than this is not a difference; gaps to the best that are larger are in bold.\n", .{ 100 * noise, s.rows[s.noise_row].model.name });
        var beaten: usize = 0;
        for (s.rows[1..]) |row| beaten += @intFromBool(s.rows[0].mean - row.mean > noise);
        if (beaten == 0) try out.writeAll("- No model is below the best by more than the noise: on these records they are level.\n");
    } else try out.writeAll("- One fold seed only: there is no noise floor, so no gap here can be called a difference. Run at least two fold seeds.\n");
    for (s.rows) |row| {
        if (row.same_as) |j| try out.print("- {s} predicted every row exactly as {s} did: one model under two descriptions.\n", .{ row.model.name, s.rows[j].model.name });
        if (row.model.seeds.items.len < s.seeds.len) try out.print("- {s} has records for {d} of the {d} fold seeds; its mean is over those.\n", .{ row.model.name, row.model.seeds.items.len, s.seeds.len });
    }
    try out.writeAll("- A score is the mean of a model's starts under that fold seed; seconds are the records' own, summed.\n");
}

test "shareRight counts predictions on the answer's side of one half" {
    const pred = [_]f32{ 0.9, 0.2, 0.6, 0.4 };
    const truth = [_]f32{ 1, 0, 0, 1 };
    try std.testing.expectEqual(0.5, shareRight(&pred, &truth));
}

test "the table: mean of the starts per fold seed, best first, the noise floor the widest range" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var truth = [_]f32{ 1, 0, 1, 0 };
    var all_right = [_]f32{ 0.9, 0.1, 0.8, 0.2 };
    var three_right = [_]f32{ 0.9, 0.1, 0.8, 0.7 };
    var half_right = [_]f32{ 0.9, 0.1, 0.3, 0.7 };
    var fold = [_]u16{ 0, 0, 1, 1 };
    var folds = [_]load.Folds{ .{ .seed = 1, .of = &fold, .from = "" }, .{ .seed = 2, .of = &fold, .from = "" } };

    // steady: 75% under both fold seeds. swinging: 100% and 50% (its two starts 50% and 50%).
    var steady: load.Model = .{ .name = "steady", .key = "s", .tool = "t", .args = &.{} };
    var swinging: load.Model = .{ .name = "swinging", .key = "w", .tool = "t", .args = &.{} };
    for ([_]u64{ 1, 2 }) |seed| {
        try steady.seeds.append(arena, .{ .seed = seed });
        try steady.seeds.items[steady.seeds.items.len - 1].starts.append(arena, .{ .record_id = "", .pred = &three_right });
        try swinging.seeds.append(arena, .{ .seed = seed });
    }
    try swinging.seeds.items[0].starts.append(arena, .{ .record_id = "", .pred = &all_right });
    try swinging.seeds.items[1].starts.append(arena, .{ .record_id = "", .pred = &half_right });
    try swinging.seeds.items[1].starts.append(arena, .{ .record_id = "", .pred = &half_right });
    var models = [_]load.Model{ steady, swinging };
    const l: load.Loaded = .{ .data = "d", .sha256 = "abcdef0123", .label = "y", .n_rows = 4, .truth = &truth, .models = &models, .folds = &folds };

    const s = try measure(std.testing.allocator, arena, &l);
    try std.testing.expectEqualSlices(u64, &.{ 1, 2 }, s.seeds);
    // Equal means (75%): the order is then the records' own.
    try std.testing.expectEqualStrings("steady", s.rows[0].model.name);
    try std.testing.expectEqualSlices(f64, &.{ 0.75, 0.75 }, s.rows[0].per_seed);
    try std.testing.expectEqualSlices(f64, &.{ 1.0, 0.5 }, s.rows[1].per_seed);
    try std.testing.expectEqual(0.75, s.rows[1].mean);
    try std.testing.expectEqual(0.5, s.rows[1].range);
    try std.testing.expectEqual(1, s.rows[1].starts_least);
    try std.testing.expectEqual(2, s.rows[1].starts_most);
    try std.testing.expectEqual(0.5, s.noise.?);
    try std.testing.expectEqual(1, s.noise_row);

    var text: std.Io.Writer.Allocating = .init(arena);
    try write(&text.writer, &l, &s);
    try std.testing.expect(std.mem.find(u8, text.written(), "| swinging | 100.00 | 50.00 | 75.00 | 0.00 | 50.00 | 1-2 |") != null);
    try std.testing.expect(std.mem.find(u8, text.written(), "Noise floor: **50.00 points**") != null);
}
