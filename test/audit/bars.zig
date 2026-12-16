// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/bars.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const eighths = @import("audit").bars.eighths;
const full = @import("audit").bars.full;
const bar = @import("audit").bars.bar;
const sparkline = @import("audit").bars.sparkline;
const testing = std.testing;
const drawn = @import("audit").bars.drawn;

test "bar: full, empty, eighths, tiny shares still show, always `width` cells" {
    const cases = [_]struct { share: f64, want: []const u8 }{
        .{ .share = 1, .want = "████" },
        .{ .share = 0, .want = "    " },
        .{ .share = 0.5, .want = "██  " },
        .{ .share = 0.5 + 1.0 / 32.0, .want = "██▏ " },
        .{ .share = 0.001, .want = "▏   " },
        .{ .share = 7.0 / 32.0, .want = "▉   " },
        .{ .share = 2, .want = "████" },
        .{ .share = std.math.nan(f64), .want = "    " },
    };
    for (cases) |c| {
        const got = try drawn(bar, .{ c.share, 4 });
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(c.want, got);
    }
}

test "sparkline: zero is a gap, max is a full block, small nonzero is the lowest level" {
    const got = try drawn(sparkline, .{@as([]const usize, &.{ 0, 1, 50, 100, 13 })});
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(" ▁▄█▂", got);
}
