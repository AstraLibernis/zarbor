// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of compare/src/scores.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const load = @import("compare").load;
const shareRight = @import("compare").scores.shareRight;
const measure = @import("compare").scores.measure;
const write = @import("compare").scores.write;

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
