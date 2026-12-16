// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/table/groups.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const tb = @import("zneuro").table;
const Column = @import("zneuro").groups.Column;
const groupsOf = @import("zneuro").groups.groupsOf;
const membersOf = @import("zneuro").groups.membersOf;
const freeMembers = @import("zneuro").groups.freeMembers;

test "membersOf: groups capped at `cap` others" {
    const a = std.testing.allocator;
    var g: [12]i32 = @splat(3);
    const m = try membersOf(a, &g, 7);
    defer freeMembers(a, m);
    for (m) |x| try std.testing.expectEqual(@as(usize, 7), x.len);
    for (m, 0..) |x, r| for (x) |o| try std.testing.expect(o != r);
}

test "keys named on the command line: a column's text, cut at a stop, random with its sizes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.BadKey, Column.parse(""));
    try std.testing.expectError(error.BadKey, Column.parse("/,"));
    try std.testing.expectError(error.BadKey, Column.parse("Name/,,"));
    const cut = try Column.parse("Name/,");
    try std.testing.expectEqualStrings("Name", cut.name);
    try std.testing.expectEqual(@as(?u8, ','), cut.stop);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "k.csv", .data =
        \\Id,Group,Name,n
        \\1,g1,"Ash, A",1
        \\2,g1,"Ash, B",2
        \\3,g2,"Birch, C",3
        \\4,,"Cole, D",4
        \\5,g2,"Ash, E",5
        \\
    });
    const path = try std.Io.Dir.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "k.csv" });
    defer a.free(path);
    var frame = try tb.readFile(a, io, path, null);
    defer frame.deinit();

    const g = try groupsOf(a, &frame, .{ .column = try Column.parse("Group") }, 1);
    defer a.free(g);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 1, -1, 1 }, g);
    const s = try groupsOf(a, &frame, .{ .column = cut }, 1);
    defer a.free(s);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 1, 2, 0 }, s);
    // Random groups keep the key's sizes: two groups of two, one row alone.
    const r = try groupsOf(a, &frame, .{ .random = try Column.parse("Group") }, 3);
    defer a.free(r);
    var sizes: [2]usize = @splat(0);
    var alone: usize = 0;
    for (r) |id| if (id < 0) {
        alone += 1;
    } else {
        sizes[@intCast(id)] += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), alone);
    try std.testing.expectEqualSlices(usize, &.{ 2, 2 }, &sizes);
    // Cutting a number column is refused, not silently a group of one per row.
    try std.testing.expectError(error.KeyCutOnNumberColumn, groupsOf(a, &frame, .{ .column = try Column.parse("n/_") }, 1));
    try std.testing.expectError(error.NoGroupColumn, groupsOf(a, &frame, .{ .column = try Column.parse("Ticket") }, 1));
}
