// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of compare/src/load.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const record = @import("record");
const Problem = @import("compare").load.Problem;
const load = @import("compare").load.load;
const samePredictions = @import("compare").load.samePredictions;
const testing = std.testing;
const Fixture = @import("compare").load.Fixture;
const seed1 = @import("compare").load.seed1;

// A trees record: both fold seeds in one, the second as folds 2 and 3.
const both_seeds = seed1 ++ [_]Fixture.Row{ .{ .row = 0, .fold = 2, .label = 1, .pred = 0.8 }, .{ .row = 2, .fold = 2, .label = 1, .pred = 0.7 }, .{ .row = 1, .fold = 3, .label = 0, .pred = 0.6 }, .{ .row = 3, .fold = 3, .label = 0, .pred = 0.3 } };

test "records become models, fold seeds and starts; a trees record's repeats are fold seeds" {
    var f = try Fixture.init();
    defer f.deinit();
    const arena = f.arena_state.allocator();
    _ = try f.record_("a-trees", "trees", "aa", 1, &.{ .{ "algo", "gbdt" }, .{ "repeats", "2" } }, &both_seeds);
    // Two starts of one network under fold seed 1: the seed flag is not part of the model.
    _ = try f.record_("b-net-1", "net", "aa", 1, &.{ .{ "seed", "1" }, .{ "bins", "0" } }, &seed1);
    _ = try f.record_("c-net-2", "net", "aa", 1, &.{ .{ "seed", "2" }, .{ "bins", "0" } }, &seed1);
    // The same tool with another setting is another model, named apart by that setting.
    _ = try f.record_("d-net-bins", "net", "aa", 1, &.{ .{ "seed", "1" }, .{ "bins", "8" } }, &seed1);

    var problem: Problem = .{};
    const runs = try std.Io.Dir.path.join(arena, &.{ f.base, "runs" });
    const l = try load(testing.allocator, arena, testing.io, &.{runs}, &problem);
    try testing.expectEqual(4, l.n_rows);
    try testing.expectEqualSlices(f32, &.{ 1, 0, 1, 0 }, l.truth);
    try testing.expectEqual(3, l.models.len);
    try testing.expectEqual(2, l.folds.len);
    try testing.expectEqualSlices(u16, &.{ 0, 1, 0, 1 }, l.folds[1].of);

    const trees = l.models[0];
    try testing.expectEqualStrings("trees", trees.name);
    try testing.expectEqual(2, trees.seeds.items.len);
    try testing.expectEqualSlices(f32, &.{ 0.8, 0.6, 0.7, 0.3 }, trees.of(2).?.starts.items[0].pred);
    const net = l.models[1];
    try testing.expectEqualStrings("net (bins=0)", net.name);
    try testing.expectEqual(1, net.seeds.items.len);
    try testing.expectEqual(2, net.of(1).?.starts.items.len);
    try testing.expectEqual(3.0, net.seconds);
    try testing.expectEqualStrings("net (bins=8)", l.models[2].name);
    try testing.expect(samePredictions(&l.models[1], &l.models[1]));
    try testing.expect(!samePredictions(&l.models[0], &l.models[1]));
}

fn expectRefused(f: *Fixture, dirs: []const []const u8, part: []const u8) !void {
    var problem: Problem = .{};
    try testing.expectError(error.Refused, load(testing.allocator, f.arena_state.allocator(), testing.io, dirs, &problem));
    if (std.mem.find(u8, problem.text, part) == null) {
        std.log.err("refused for another reason: {s}", .{problem.text});
        return error.TestUnexpectedResult;
    }
}

test "records of another table, another fold, other answers or missing rows are refused" {
    var f = try Fixture.init();
    defer f.deinit();
    const good = try f.record_("good", "trees", "aa", 1, &.{}, &seed1);

    const other_data = try f.record_("other-data", "net", "bb", 1, &.{}, &seed1);
    try expectRefused(&f, &.{ good, other_data }, "different data");

    var moved = seed1;
    moved[1].fold = 1; // one row dealt into the other fold
    moved[2].fold = 0;
    const other_fold = try f.record_("other-fold", "net", "aa", 1, &.{}, &moved);
    try expectRefused(&f, &.{ good, other_fold }, "different folds");

    var flipped = seed1;
    flipped[3].label = 1;
    const other_answer = try f.record_("other-answer", "net", "aa", 1, &.{}, &flipped);
    try expectRefused(&f, &.{ good, other_answer }, "different answers");

    const short = try f.record_("short", "net", "aa", 1, &.{}, seed1[0..3]);
    try expectRefused(&f, &.{ good, short }, "different rows");
    const gap = try f.record_("gap", "net", "aa", 1, &.{}, &.{ seed1[0], seed1[1], seed1[3] });
    try expectRefused(&f, &.{ good, gap }, "never out of fold");

    try expectRefused(&f, &.{f.base}, "no run records");
}
