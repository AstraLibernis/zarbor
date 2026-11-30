// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Small JSON writers for the data files the pages under docs/view read.

const std = @import("std");

/// [1,0,...] for a list of bools.
pub fn bools(w: *std.Io.Writer, cells: []const bool) !void {
    try w.writeAll("[");
    for (cells, 0..) |c, i| try w.print("{s}{d}", .{ if (i > 0) "," else "", @intFromBool(c) });
    try w.writeAll("]");
}

/// Numbers to 4 decimals; NaN as null.
pub fn floats(w: *std.Io.Writer, vals: anytype) !void {
    try w.writeAll("[");
    for (vals, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        if (std.math.isNan(v)) try w.writeAll("null") else try w.print("{d:.4}", .{v});
    }
    try w.writeAll("]");
}

/// A JSON string, quotes and backslashes escaped.
pub fn str(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeAll("\"");
    for (s) |c| switch (c) {
        '"', '\\' => try w.print("\\{c}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeAll("\"");
}
