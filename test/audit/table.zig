// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/table.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const bom = @import("audit").table.bom;
const parse = @import("audit").table.parse;

const testing = std.testing;

test "clean file: no issues, fields borrowed" {
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const t = try parse(a.allocator(), .train, "t", "id,x\n1,a\n2,b\n");
    try testing.expectEqual(@as(usize, 2), t.n_rows);
    try testing.expectEqualStrings("b", t.cols[1][1]);
    try testing.expectEqual(@as(usize, 3), t.records[1]);
    try testing.expect(!t.issues.bom and t.issues.crlf == 0 and t.issues.lf == 3);
    try testing.expect(t.issues.final_newline and t.issues.parse_error == null);
}

test "BOM, CRLF, blank line, ragged rows, missing final newline" {
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const t = try parse(a.allocator(), .train, "t", bom ++ "id,x\r\n1,a\r\n\r\n2\r\n3,c,extra\r\n4,d");
    try testing.expect(t.issues.bom);
    try testing.expectEqualStrings("id", t.names[0]);
    try testing.expectEqual(@as(usize, 5), t.issues.crlf);
    try testing.expect(!t.issues.final_newline);
    try testing.expectEqual(@as(usize, 1), t.issues.blank.count);
    try testing.expectEqual(@as(usize, 3), t.issues.blank.at[0]);
    try testing.expectEqual(@as(usize, 2), t.issues.ragged.count);
    try testing.expectEqualSlices(usize, &.{ 4, 5 }, t.issues.ragged.slice());
    try testing.expectEqual(@as(usize, 2), t.n_rows);
    try testing.expectEqualStrings("d", t.cols[1][1]);
}

test "escaped quote survives the next record reusing scratch" {
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const t = try parse(a.allocator(), .train, "t", "id,x\n1,\"say \"\"hi\"\"\"\n2,\"a\"\"b\"\n");
    try testing.expectEqualStrings("say \"hi\"", t.cols[1][0]);
    try testing.expectEqualStrings("a\"b", t.cols[1][1]);
}

test "unterminated quote is reported with its record, earlier rows kept" {
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const t = try parse(a.allocator(), .train, "t", "id,x\n1,a\n2,\"oops\n");
    try testing.expectEqual(@as(usize, 1), t.n_rows);
    try testing.expectEqual(@as(usize, 3), t.issues.parse_error.?.record);
}

test "NUL bytes and invalid UTF-8 are counted" {
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const t = try parse(a.allocator(), .train, "t", "id,x\n1,a\x00\n2,\xC0\n");
    try testing.expectEqual(@as(usize, 1), t.issues.nul);
    try testing.expect(!t.issues.utf8_valid);
}
