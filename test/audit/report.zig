// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/report.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const Writer = std.Io.Writer;
const columnLine = @import("audit").report.columnLine;

test "column line lists categorical levels most frequent first" {
    const testing = std.testing;
    const tbl = @import("audit").table;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tables = [_]tbl.Table{try tbl.parse(arena, .train, "train", "id,c\n0,rare\n1,top\n2,top\n3,top\n4,mid\n5,mid\n6,x\n7,y\n")};
    const a = try an.analyze(arena, &tables, .{});
    var buf: Writer.Allocating = .init(arena);
    try columnLine(&buf.writer, &a.columns[1], 4, a.column_stats, 1);
    try testing.expect(std.mem.find(u8, buf.written(), "top 37.5% · mid 25.0% · rare 12.5% · x 12.5% · … 1 more") != null);
}
