// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/analyze.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const tbl = @import("audit").table;
const Table = @import("audit").table.Table;
const Role = @import("audit").analyze.Role;
const Code = @import("audit").analyze.Code;
const Kind = @import("audit").analyze.Kind;
const Analysis = @import("audit").analyze.Analysis;
const analyze = @import("audit").analyze.analyze;

const testing = std.testing;

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tables: std.ArrayList(Table) = .empty,

    fn init() Fixture {
        return .{ .arena = .init(testing.allocator) };
    }
    fn deinit(f: *Fixture) void {
        f.arena.deinit();
    }
    fn add(f: *Fixture, role: Role, csv: []const u8) !void {
        const al = f.arena.allocator();
        try f.tables.append(al, try tbl.parse(al, role, @tagName(role), csv));
    }
    fn run(f: *Fixture) !Analysis {
        return analyze(f.arena.allocator(), f.tables.items, .{});
    }
};

fn findingCount(a: *const Analysis, code: Code) usize {
    var n: usize = 0;
    for (a.findings.items) |f| n += @intFromBool(f.code == code);
    return n;
}

test "clean pair: target inferred, nothing above info" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x,c,y\n0,1.5,a,True\n1,2.5,b,False\n2,3.5,a,True\n");
    try f.add(.@"test", "id,x,c\n3,2.0,b\n4,3.0,a\n");
    try f.add(.sub, "id,y\n3,0.5\n4,0.5\n");
    // Three rows cannot match two on distribution; shift has its own test.
    const a = try analyze(f.arena.allocator(), f.tables.items, .{ .shift_warn = 1 });
    try testing.expectEqualStrings("y", a.columns[a.target.?].name);
    try testing.expectEqual(@as(usize, 0), a.count(.err));
    try testing.expectEqual(@as(usize, 0), a.count(.warn));
    try testing.expectEqual(@as(?u32, 0), a.target_positive);
}

test "numeric column: markers, junk, padding, non-finite" {
    var f = Fixture.init();
    defer f.deinit();
    var csv: std.ArrayList(u8) = .empty;
    const al = f.arena.allocator();
    try csv.appendSlice(al, "id,x\n");
    for (0..200) |i| try csv.print(al, "{d},{d}\n", .{ i, i % 7 });
    try csv.appendSlice(al, "200,NA\n201,\n202, 3\n203,abc\n204,inf\n");
    try f.add(.train, csv.items);
    const a = try f.run();
    const x = a.columns[1];
    try testing.expectEqual(Kind.numeric, x.kind);
    const p = x.at(.train).?;
    try testing.expectEqual(@as(usize, 1), p.markers);
    try testing.expectEqual(@as(usize, 1), p.empty);
    try testing.expectEqual(@as(usize, 1), p.junk.count);
    try testing.expectEqual(@as(usize, 1), p.nonfinite);
    try testing.expectEqual(@as(usize, 1), p.padded.count);
    try testing.expectEqual(@as(f64, 3), p.num[202]);
    try testing.expect(std.math.isNan(p.num[203]));
    try testing.expect(a.has(.mixed_missing) and a.has(.junk) and a.has(.nonfinite) and a.has(.padded));
}

test "too many text values make a column categorical, reported as mixed" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x\n0,1\n1,2\n2,three\n");
    const a = try f.run();
    try testing.expectEqual(Kind.categorical, a.columns[1].kind);
    try testing.expect(a.has(.mixed_type));
}

test "case variants fold into one level spelled the most common way" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,c\n0,Eco\n1,Eco\n2,eco\n3,Business\n");
    try f.add(.@"test", "id,c\n4,ECO\n5,Business\n");
    const a = try f.run();
    const c = a.columns[1];
    try testing.expectEqual(@as(usize, 2), c.levels.len);
    try testing.expectEqualStrings("Eco", c.levels[0]);
    try testing.expectEqual(c.at(.train).?.cat[0], c.at(.@"test").?.cat[0]);
    try testing.expectEqual(@as(usize, 1), findingCount(&a, .case_variants));
}

test "unseen test level and level-mix shift" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,c,y\n0,a,1\n1,a,0\n2,b,1\n");
    try f.add(.@"test", "id,c\n3,z\n4,b\n");
    const a = try f.run();
    try testing.expect(a.has(.unseen_levels) and a.has(.shift));
}

test "duplicate rows, conflicting labels, train/test copies" {
    // Mask 0: every row hashes alike, so only value comparison can tell
    // rows apart. Full hash: the normal path. Both must agree.
    for ([_]u64{ std.math.maxInt(u64), 0 }) |mask| {
        var f = Fixture.init();
        defer f.deinit();
        try f.add(.train, "id,x,c,y\n0,1,a,1\n1,1.0,A,1\n2,1,a,0\n3,2,b,0\n");
        try f.add(.@"test", "id,x,c\n4,2,b\n5,9,z\n");
        const a = try analyze(f.arena.allocator(), f.tables.items, .{ .row_hash_mask = mask });
        var dup_msg: ?[]const u8 = null;
        var conflict_msg: ?[]const u8 = null;
        for (a.findings.items) |fd| {
            if (fd.code == .duplicate_rows and fd.table == .train) dup_msg = fd.msg;
            if (fd.code == .conflicting_labels) conflict_msg = fd.msg;
        }
        try testing.expectEqualStrings("2 rows repeat an earlier row's features (1 also with the same target)", dup_msg.?);
        // Row 2 (record 4) conflicts with row 0; row 1 (record 3) agrees.
        try testing.expect(std.mem.find(u8, conflict_msg.?, "(records { 4 })") != null);
        try testing.expectEqual(@as(usize, 1), findingCount(&a, .cross_duplicates));
    }
}

test "id problems: duplicates, train/test overlap, unsorted" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x,y\n2,1,0\n1,2,1\n1,3,0\n");
    try f.add(.@"test", "id,x\n2,5\n");
    const a = try f.run();
    var errs: usize = 0;
    var unsorted = false;
    for (a.findings.items) |fd| if (fd.code == .id) {
        errs += @intFromBool(fd.sev == .err);
        unsorted = unsorted or std.mem.find(u8, fd.msg, "not in id order") != null;
    };
    try testing.expectEqual(@as(usize, 2), errs);
    try testing.expect(unsorted);
}

test "submission must match test ids in order" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x,y\n0,1,0\n1,2,1\n");
    try f.add(.@"test", "id,x\n2,5\n3,6\n");
    try f.add(.sub, "id,y\n3,0.5\n2,0.5\n");
    const a = try f.run();
    try testing.expectEqual(@as(usize, 1), a.count(.err));
    try testing.expect(a.has(.submission));
}

test "schema: test missing a feature is an error" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x,z,y\n0,1,1,0\n");
    try f.add(.@"test", "id,x\n1,2\n");
    var a = try analyze(f.arena.allocator(), f.tables.items, .{ .target = "y" });
    _ = &a;
    try testing.expect(a.has(.schema));
    try testing.expect(a.count(.err) >= 1);
}

test "-0 and 0 are one value for duplicate detection" {
    var f = Fixture.init();
    defer f.deinit();
    try f.add(.train, "id,x,y\n0,-0,1\n1,0,1\n2,-0.0,1\n");
    const a = try f.run();
    var msg: ?[]const u8 = null;
    for (a.findings.items) |fd| if (fd.code == .duplicate_rows) {
        msg = fd.msg;
    };
    try testing.expect(std.mem.startsWith(u8, msg.?, "2 rows repeat"));
}
