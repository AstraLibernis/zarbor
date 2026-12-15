// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Which rows share a key (the keys of the `hubgroups` experiment, docs/archive/PLAN-2026-12-15.md "Group hubs"):
//! a key names a column whose text (cut at a stop, if given) puts rows in one group, or random
//! groups with the sizes of a column's groups (the control). `groupsOf` gives each row its
//! group's id, `membersOf` each row's other members. Key specs and text ids are base `errors`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tb = @import("table.zig");
const errors = @import("errors");

/// A column's text names the group: rows with the same text (up to `stop`, if given) share
/// one. Spelled `COLUMN` or `COLUMN/STOP` on the command line (`Name/,`: Titanic's surname).
pub const Column = struct {
    spec: []const u8,
    name: []const u8,
    stop: ?u8 = null,

    pub fn parse(spec: []const u8) error{BadKey}!Column {
        const k = try errors.KeySpec.parse(spec);
        if (k.name.len == 0) return error.BadKey;
        return .{ .spec = spec, .name = k.name, .stop = k.stop };
    }
};

/// Which rows form a group: none, a column's text, or (the control) random groups with the
/// sizes of a column's groups.
pub const Key = union(enum) {
    none,
    column: Column,
    random: Column,

    pub fn label(k: Key, gpa: Allocator) ![]const u8 {
        return switch (k) {
            .none => "none",
            .column => |c| c.spec,
            .random => |c| try gpa.print("random (sizes of {s})", .{c.spec}),
        };
    }
};

/// Per row, its group's id, or -1 for a row in no group (alone, or an empty key field).
pub fn groupsOf(gpa: Allocator, f: *const tb.Frame, key: Key, seed: u64) ![]i32 {
    const g = try gpa.alloc(i32, f.n_rows);
    errdefer gpa.free(g);
    @memset(g, -1);
    switch (key) {
        .none => {},
        .column => |col| {
            const c = f.columnIndex(col.name) orelse return error.NoGroupColumn;
            try idsByText(gpa, f, c, g, col.stop);
        },
        .random => |col| {
            // The column's group sizes, members drawn at random: the same sizes, no real link.
            const t = try groupsOf(gpa, f, .{ .column = col }, seed);
            defer gpa.free(t);
            const order = try tb.allRows(gpa, f.n_rows);
            defer gpa.free(order);
            var prng: std.Random.DefaultPrng = .init(seed);
            prng.random().shuffle(u32, order);
            for (order, t) |row, id| g[row] = id;
        },
    }
    return g;
}

/// Rows with the same text in column `c` (up to `stop`, if given) share an id; empty fields none.
fn idsByText(gpa: Allocator, f: *const tb.Frame, c: usize, g: []i32, stop: ?u8) !void {
    var ids: TextIds = .{};
    defer ids.deinit(gpa);
    try assignIds(&ids, gpa, f, c, g, stop);
}

/// Group ids by text, shared across frames: the same text in two files is one group (base errors).
pub const TextIds = errors.TextIds;

/// Each row's group id from column `c` of `f` (a number column's value written out as text);
/// rows with a missing or empty field keep their -1.
pub fn assignIds(ids: *TextIds, gpa: Allocator, f: *const tb.Frame, c: usize, g: []i32, stop: ?u8) !void {
    // A number column has no text to cut ("0001_01" reads as 101): every row would be alone.
    if (stop != null and f.kinds[c] != .categorical) return error.KeyCutOnNumberColumn;
    var text_buf: [64]u8 = undefined;
    for (g, 0..) |*out, r| {
        const v = f.values[c][r];
        if (std.math.isNan(v)) continue;
        const text = errors.cutAt(if (f.kinds[c] == .categorical)
            f.levels[c][@intFromFloat(v)] // zsnag:ok: a categorical value is its level's index
        else
            try std.mem.print(&text_buf, "{d}", .{v}), stop);
        if (text.len == 0) continue;
        out.* = try ids.id(gpa, text);
    }
}

/// Each row's other group members, in row order, at most `cap`. Caller frees with
/// `freeMembers`.
pub fn membersOf(gpa: Allocator, g: []const i32, cap: usize) ![][]u32 {
    var by: std.array_hash_map.Auto(i32, std.ArrayList(u32)) = .empty;
    defer {
        for (by.values()) |*l| l.deinit(gpa);
        by.deinit(gpa);
    }
    for (g, 0..) |id, r| if (id >= 0) {
        const e = try by.getOrPut(gpa, id);
        if (!e.found_existing) e.value_ptr.* = .empty;
        try e.value_ptr.append(gpa, @intCast(r));
    };
    const m = try gpa.alloc([]u32, g.len);
    var made: usize = 0;
    errdefer freeMembers(gpa, m[0..made]);
    for (g, 0..) |id, r| {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        if (id >= 0) for (by.get(id).?.items) |o| {
            if (o == r) continue;
            if (list.items.len == cap) break;
            try list.append(gpa, o);
        };
        m[r] = try list.toOwnedSlice(gpa);
        made += 1;
    }
    return m;
}

pub fn freeMembers(gpa: Allocator, m: [][]u32) void {
    for (m) |x| gpa.free(x);
    gpa.free(m);
}

// ---- tests -----------------------------------------------------------------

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
