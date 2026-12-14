// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The library's notes (a pin that failed, a missing validation layer, a Vulkan loader message).
//! They go to stderr unless the program says otherwise: it sets `sink` once at start to send
//! them elsewhere (zstrata's measuring programs put them in their report), or to null to drop
//! them. A warning nobody sees is a warning lost, so silence is the program's choice, not the
//! default.

const std = @import("std");

/// Where notes go: stderr by default; null drops them.
pub var sink: ?*const fn (text: []const u8) void = toStderr;

/// The default sink: the text as it is, on stderr.
pub fn toStderr(text: []const u8) void {
    std.debug.print("{s}", .{text});
}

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

test "log: silent with a null sink, formatted with one" {
    const Seen = struct {
        var text: [64]u8 = undefined;
        var len: usize = 0;
        fn take(t: []const u8) void {
            @memcpy(text[0..t.len], t);
            len = t.len;
        }
    };
    try std.testing.expect(sink == toStderr);
    sink = null;
    defer sink = toStderr;
    note("dropped {d}\n", .{1});
    try std.testing.expectEqual(@as(usize, 0), Seen.len);
    sink = Seen.take;
    note("cpu {d}\n", .{7});
    try std.testing.expectEqualStrings("cpu 7\n", Seen.text[0..Seen.len]);
}
