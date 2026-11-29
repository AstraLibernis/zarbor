// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Saved results for experiments: every run appends tab-separated rows to
//! a file under docs/history, each stamped with the date, the commit and
//! whether the tree had changes, so a later run can show what moved.
//!
//! Paths are relative to the repository root (`build_options.repo_root`,
//! set by build.zig), wherever the tool is run from, and git runs there.

const std = @import("std");
const repo_root = @import("build_options").repo_root;

pub const Stamp = struct { date: []const u8, commit: []const u8, dirty: bool };

fn git(arena: std.mem.Allocator, io: std.Io, argv: []const []const u8) ?[]const u8 {
    const res = std.process.run(arena, io, .{ .argv = argv }) catch return null;
    return switch (res.term) {
        .exited => |code| if (code == 0) std.mem.trim(u8, res.stdout, " \r\n") else null,
        else => null,
    };
}

/// Now (UTC, to the minute), HEAD's short hash, and whether tracked files
/// differ from it.
pub fn stampNow(arena: std.mem.Allocator, io: std.Io) !Stamp {
    const secs = std.Io.Clock.real.now(io).toSeconds();
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(secs, 0)) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    const date = try arena.print("{d}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2} UTC", .{ yd.year, md.month.numeric(), md.day_index + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour() });
    const commit = git(arena, io, &.{ "git", "-C", repo_root, "rev-parse", "--short", "HEAD" }) orelse "unknown";
    const changes = git(arena, io, &.{ "git", "-C", repo_root, "status", "--porcelain", "--untracked-files=no" });
    return .{ .date = date, .commit = commit, .dirty = if (changes) |c| c.len > 0 else true };
}

fn openRoot(io: std.Io) !std.Io.Dir {
    return std.Io.Dir.openDirAbsolute(io, repo_root, .{});
}

/// The text of `path` (relative to the repository root), or "" when it
/// does not exist yet.
pub fn read(arena: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const root = try openRoot(io);
    defer root.close(io);
    return root.readFileAlloc(io, path, arena, .limited(256 << 20)) catch |err| switch (err) {
        error.FileNotFound => "",
        else => err,
    };
}

/// Replaces `path` (relative to the repository root, folders made as
/// needed) with `old` (or `header` when it is empty), then `lines`, each
/// already tab-separated and ending in a newline. The new text goes to a
/// temporary file renamed over the old one, so an interrupted write leaves
/// the old history whole.
pub fn write(io: std.Io, path: []const u8, header: []const u8, old: []const u8, lines: []const u8) !void {
    const root = try openRoot(io);
    defer root.close(io);
    var af = try root.createFileAtomic(io, path, .{ .make_path = true, .replace = true });
    defer af.deinit(io);
    var buf: [16384]u8 = undefined;
    var fw = af.file.writerStreaming(io, &buf);
    const w = &fw.interface;
    if (old.len == 0) try w.writeAll(header) else {
        try w.writeAll(old);
        if (old[old.len - 1] != '\n') try w.writeAll("\n");
    }
    try w.writeAll(lines);
    try w.flush();
    try af.replace(io);
}

/// Two-sided sign test: the chance of a split at least this uneven between
/// `wins` and `losses` if either side were equally likely (ties dropped).
pub fn signTest(wins: usize, losses: usize) f64 {
    const n = wins + losses;
    if (n == 0) return 1;
    const k = @min(wins, losses);
    // P(X <= k) for X ~ Binomial(n, 1/2), term by term from 2^-n.
    var term: f64 = std.math.pow(f64, 0.5, @floatFromInt(n));
    var tail: f64 = 0;
    for (0..k + 1) |i| {
        tail += term;
        term = term * @as(f64, @floatFromInt(n - i)) / @as(f64, @floatFromInt(i + 1));
    }
    return @min(1, 2 * tail);
}

test "sign test: an even split is 1, a one-sided 10-0 is 2/1024" {
    try std.testing.expectEqual(1, signTest(5, 5));
    try std.testing.expectApproxEqRel(2.0 / 1024.0, signTest(10, 0), 1e-12);
    try std.testing.expectApproxEqRel(signTest(0, 10), signTest(10, 0), 1e-12);
    // 8 against 2: P(X <= 2) = (1 + 10 + 45) / 1024, twice.
    try std.testing.expectApproxEqRel(112.0 / 1024.0, signTest(8, 2), 1e-12);
}
