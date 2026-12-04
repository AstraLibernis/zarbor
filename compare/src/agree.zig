// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Agreement: where two models are right and wrong on the same rows. Two models with the same
//! score can make the same mistakes (nothing to gain from having both) or different ones (each
//! knows something the other does not). Mistakes that fell independently would hit the same
//! row in `rows x share wrong of one x share wrong of the other` cases; more than that means
//! the two fail on the same rows.
//!
//! A model's answer for a row under a fold seed is its starts' mean prediction against one
//! half, so a model with several starts answers as their average (which can score a little
//! differently from the mean of the starts in the scores table).

const std = @import("std");
const load = @import("load.zig");
const Allocator = std.mem.Allocator;

/// Rows by who is right, summed over the fold seeds two models share.
pub const Pair = struct {
    a: usize,
    b: usize,
    /// Fold seeds both have.
    seeds: usize = 0,
    both_right: usize = 0,
    only_a: usize = 0,
    only_b: usize = 0,
    both_wrong: usize = 0,
    /// Both wrong if their mistakes fell independently, summed like the counts.
    both_wrong_independent: f64 = 0,

    pub fn rows(p: Pair) usize {
        return p.both_right + p.only_a + p.only_b + p.both_wrong;
    }

    /// The share of rows where the two give different answers.
    pub fn disagree(p: Pair) f64 {
        return @as(f64, @floatFromInt(p.only_a + p.only_b)) / @as(f64, @floatFromInt(p.rows()));
    }

    /// The share of rows at least one of them gets right: what picking the right one of the
    /// two for every row would score.
    pub fn eitherRight(p: Pair) f64 {
        return 1 - @as(f64, @floatFromInt(p.both_wrong)) / @as(f64, @floatFromInt(p.rows()));
    }

    /// Both wrong against what independent mistakes give: 1 = independent, above 1 = the same
    /// rows.
    pub fn overlap(p: Pair) f64 {
        return @as(f64, @floatFromInt(p.both_wrong)) / p.both_wrong_independent;
    }
};

pub const Agreement = struct {
    /// Every pair of models (in `Loaded.models` order) with a fold seed in common.
    pairs: []Pair,
    /// Per row: under how many (model, fold seed) answers it was wrong, and out of how many.
    wrong: []u32,
    answers: u32,
    /// Rows every model gets wrong under every fold seed, and rows none ever gets wrong.
    never_right: usize,
    always_right: usize,
};

/// `right[r]`: the mean of the starts' predictions is on the answer's side of one half.
fn rightRows(arena: Allocator, sr: *const load.SeedRuns, truth: []const f32) ![]bool {
    const right = try arena.alloc(bool, truth.len);
    for (right, truth, 0..) |*ok, y, r| {
        var sum: f64 = 0;
        for (sr.starts.items) |st| sum += st.pred[r];
        ok.* = (sum / @as(f64, @floatFromInt(sr.starts.items.len)) > 0.5) == (y > 0.5);
    }
    return right;
}

pub fn measure(arena: Allocator, l: *const load.Loaded) !Agreement {
    const n = l.n_rows;
    // right[model][seed index] or null.
    const right = try arena.alloc([]?[]bool, l.models.len);
    const wrong = try arena.alloc(u32, n);
    @memset(wrong, 0);
    var answers: u32 = 0;
    for (l.models, right) |*m, *per_seed| {
        per_seed.* = try arena.alloc(?[]bool, l.folds.len);
        for (l.folds, per_seed.*) |f, *cell| {
            const sr = m.of(f.seed) orelse {
                cell.* = null;
                continue;
            };
            cell.* = try rightRows(arena, sr, l.truth);
            for (cell.*.?, wrong) |ok, *w| w.* += @intFromBool(!ok);
            answers += 1;
        }
    }

    var pairs: std.ArrayList(Pair) = .empty;
    for (0..l.models.len) |a| for (a + 1..l.models.len) |b| {
        var p: Pair = .{ .a = a, .b = b };
        for (right[a], right[b]) |ra, rb| {
            const xa = ra orelse continue;
            const xb = rb orelse continue;
            p.seeds += 1;
            var wa: usize = 0;
            var wb: usize = 0;
            for (xa, xb) |oa, ob| {
                wa += @intFromBool(!oa);
                wb += @intFromBool(!ob);
                if (oa and ob) p.both_right += 1 else if (oa) p.only_a += 1 else if (ob) p.only_b += 1 else p.both_wrong += 1;
            }
            p.both_wrong_independent += @as(f64, @floatFromInt(wa)) * @as(f64, @floatFromInt(wb)) / @as(f64, @floatFromInt(n));
        }
        if (p.seeds != 0) try pairs.append(arena, p);
    };

    var never: usize = 0;
    var always: usize = 0;
    for (wrong) |w| {
        never += @intFromBool(w == answers);
        always += @intFromBool(w == 0);
    }
    return .{ .pairs = pairs.items, .wrong = wrong, .answers = answers, .never_right = never, .always_right = always };
}

fn pct(count: usize, of: usize) f64 {
    return 100 * @as(f64, @floatFromInt(count)) / @as(f64, @floatFromInt(of));
}

pub fn write(out: *std.Io.Writer, l: *const load.Loaded, a: *const Agreement) !void {
    try out.writeAll("\n## Agreement: who is right on which rows (% of rows, over the fold seeds both have)\n\n| first | second | both right | only the first | only the second | both wrong | both wrong if independent | one of them right |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (a.pairs) |p| {
        const rows = p.rows();
        try out.print("| {s} | {s} | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2} |\n", .{
            l.models[p.a].name,                                             l.models[p.b].name,
            pct(p.both_right, rows),                                        pct(p.only_a, rows),
            pct(p.only_b, rows),                                            pct(p.both_wrong, rows),
            100 * p.both_wrong_independent / @as(f64, @floatFromInt(rows)), 100 * p.eitherRight(),
        });
    }
    try out.print("\n- {d} of {d} rows ({d:.2}%) are wrong for every model under every fold seed; {d} ({d:.2}%) are right every time. The rest depend on the model or the folds.\n", .{ a.never_right, l.n_rows, pct(a.never_right, l.n_rows), a.always_right, pct(a.always_right, l.n_rows) });
    try out.writeAll("- \"Both wrong if independent\": what two models with these scores would share by chance. Far more than that means they fail on the same rows, and having both adds little. \"One of them right\" is the most a perfect choice between the two could score.\n- A model with several starts answers as their average here.\n");
}

const testing = std.testing;

/// A model with one start per fold seed, predicting `preds[i]` under fold seed i + 1.
fn model(arena: Allocator, name: []const u8, preds: []const []f32) !load.Model {
    var m: load.Model = .{ .name = name, .key = name, .tool = "t", .args = &.{} };
    for (preds, 1..) |p, seed| {
        try m.seeds.append(arena, .{ .seed = seed });
        try m.seeds.items[m.seeds.items.len - 1].starts.append(arena, .{ .record_id = "", .pred = p });
    }
    return m;
}

test "pairs: the four counts add up to the rows; a model against itself never disagrees" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var truth = [_]f32{ 1, 1, 1, 1, 0, 0, 0, 0 };
    // a is wrong on rows 0-3, b on rows 2-5: both wrong on 2 and 3. Independent mistakes of
    // one half each would share 8 x 1/2 x 1/2 = 2 rows: exactly chance.
    var a_pred = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4 };
    var b_pred = [_]f32{ 0.9, 0.8, 0.3, 0.4, 0.9, 0.8, 0.3, 0.4 };
    var fold = [_]u16{ 0, 1, 0, 1, 0, 1, 0, 1 };
    var folds = [_]load.Folds{.{ .seed = 1, .of = &fold, .from = "" }};
    var a_preds = [_][]f32{&a_pred};
    var b_preds = [_][]f32{&b_pred};
    var models = [_]load.Model{ try model(arena, "a", &a_preds), try model(arena, "b", &b_preds), try model(arena, "a again", &a_preds) };
    const l: load.Loaded = .{ .data = "d", .sha256 = "s", .label = "y", .n_rows = 8, .truth = &truth, .models = &models, .folds = &folds };

    const g = try measure(arena, &l);
    try testing.expectEqual(3, g.pairs.len);
    const ab = g.pairs[0];
    try testing.expectEqual(2, ab.both_right); // rows 6, 7
    try testing.expectEqual(2, ab.only_a); // rows 4, 5
    try testing.expectEqual(2, ab.only_b); // rows 0, 1
    try testing.expectEqual(2, ab.both_wrong); // rows 2, 3
    try testing.expectEqual(8, ab.rows());
    try testing.expectEqual(2.0, ab.both_wrong_independent);
    try testing.expectEqual(1.0, ab.overlap());
    try testing.expectEqual(0.5, ab.disagree());
    try testing.expectEqual(0.75, ab.eitherRight());

    // a against its copy: the same rows, twice what chance gives.
    const aa = g.pairs[1];
    try testing.expectEqual(2, aa.b);
    try testing.expectEqual(0, aa.only_a + aa.only_b);
    try testing.expectEqual(4, aa.both_wrong);
    try testing.expectEqual(2.0, aa.overlap());

    // Rows 2 and 3 are wrong for all three; rows 6 and 7 right for all three.
    try testing.expectEqual(3, g.answers);
    try testing.expectEqual(2, g.never_right);
    try testing.expectEqual(2, g.always_right);
    try testing.expectEqualSlices(u32, &.{ 2, 2, 3, 3, 1, 1, 0, 0 }, g.wrong);
}

test "several starts answer as their average; a pair needs a fold seed in common" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var truth = [_]f32{ 1, 0 };
    var s1 = [_]f32{ 0.4, 0.9 };
    var s2 = [_]f32{ 0.9, 0.2 };
    var fold = [_]u16{ 0, 1 };
    var folds = [_]load.Folds{ .{ .seed = 1, .of = &fold, .from = "" }, .{ .seed = 2, .of = &fold, .from = "" } };
    // Two starts under fold seed 1: means 0.65 (right, though the first start alone is wrong)
    // and 0.55 (wrong).
    var two: load.Model = .{ .name = "two starts", .key = "2", .tool = "t", .args = &.{} };
    try two.seeds.append(arena, .{ .seed = 1 });
    try two.seeds.items[0].starts.append(arena, .{ .record_id = "", .pred = &s1 });
    try two.seeds.items[0].starts.append(arena, .{ .record_id = "", .pred = &s2 });
    // A model with fold seed 2 only: no pair with the first.
    var late: load.Model = .{ .name = "late", .key = "l", .tool = "t", .args = &.{} };
    try late.seeds.append(arena, .{ .seed = 2 });
    try late.seeds.items[0].starts.append(arena, .{ .record_id = "", .pred = &s2 });
    var models = [_]load.Model{ two, late };
    const l: load.Loaded = .{ .data = "d", .sha256 = "s", .label = "y", .n_rows = 2, .truth = &truth, .models = &models, .folds = &folds };

    const g = try measure(arena, &l);
    try testing.expectEqual(0, g.pairs.len);
    try testing.expectEqual(2, g.answers);
    // Row 0: right for the average and for late (0.9). Row 1: wrong for the average, right
    // for late (0.2).
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, g.wrong);
}
