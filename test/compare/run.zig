// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of compare/src/run.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const calls = @import("compare").run.calls;

test "the calls: trees take the fold seeds as repeats, the network one call per fold seed" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = try calls(arena, "/bin-dir", .{ .table = "t.csv", .answer = "y", .drop = &.{"id"}, .pos_label = "yes", .fold_seeds = 2, .models = &.{ .forest, .network }, .runs = "out" });
    try std.testing.expectEqual(3, list.len);
    // The program paths are joined with the system's separator ('\\' on Windows); the logs with '/'.
    const join = std.Io.Dir.path.join;
    const want_trees = [_][]const u8{ try join(arena, &.{ "/bin-dir", "zarbor" }), "cv", "t.csv", "--label=y", "--algo=random_forest", "--eval_metric=accuracy", "--fold-seed=1", "--repeats=2", "--runs=out", "--pos-label=yes", "--drop=id" };
    try std.testing.expectEqual(want_trees.len, list[0].argv.len);
    for (want_trees, list[0].argv) |w, a| try std.testing.expectEqualStrings(w, a);
    const want_net = [_][]const u8{ try join(arena, &.{ "/bin-dir", "tablecv" }), "t.csv", "y", "--runs=out", "--bins=0", "--fourier=0", "--fold_seed=2", "--drop=id" };
    try std.testing.expectEqual(want_net.len, list[2].argv.len);
    for (want_net, list[2].argv) |w, a| try std.testing.expectEqualStrings(w, a);
    try std.testing.expectEqualStrings("out/forest.log", list[0].log);
    try std.testing.expectEqualStrings("out/network-seed2.log", list[2].log);
}
