// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of compare/src/agree.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const load = @import("compare").load;
const measure = @import("compare").agree.measure;
const model = @import("compare").agree.model;

const testing = std.testing;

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
