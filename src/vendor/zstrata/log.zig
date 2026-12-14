// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The library's notes (a pin that failed, a Vulkan loader message). The library says nothing
//! by default: it runs inside other people's programs. A program that wants the notes sets
//! `sink` once at start; zstrata's measuring programs send them to stderr.

const std = @import("std");

/// Where notes go; null (the default) drops them.
pub var sink: ?*const fn (text: []const u8) void = null;

/// Format a note and hand it to `sink`. A note longer than 1 KiB is cut at 1 KiB.
pub fn note(comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    // A note that fills the buffer is cut there: what fit is still handed on.
    w.print(fmt, args) catch |e| switch (e) {
        error.WriteFailed => {},
    };
    s(w.buffered());
}

test "log: silent without a sink, formatted with one" {
    const Seen = struct {
        var text: [64]u8 = undefined;
        var len: usize = 0;
        fn take(t: []const u8) void {
            @memcpy(text[0..t.len], t);
            len = t.len;
        }
    };
    note("dropped {d}\n", .{1});
    try std.testing.expectEqual(@as(usize, 0), Seen.len);
    sink = Seen.take;
    defer sink = null;
    note("cpu {d}\n", .{7});
    try std.testing.expectEqualStrings("cpu 7\n", Seen.text[0..Seen.len]);
}
