// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Saved results for experiments: every run appends tab-separated rows to
//! a file under docs/history, each stamped with the date, the commit and
//! whether the tree had changes, so a later run can show what moved.
//!
//! Files go under the data folder's results for neurons
//! (router.zig `locations`, found when a tool runs), with the same relative
//! paths as before (docs/history/NAME.tsv, docs/view/NAME.json), wherever
//! the tool is run from; git (for the stamp) runs in the repository
//! (`build_options.repo_root`).

const std = @import("std");
const repo_root = @import("build_options").repo_root;

pub const Stamp = struct {
    date: []const u8,
    commit: []const u8,
    dirty: bool,

    /// The `dirty` column of a history row.
    pub fn yesNo(s: Stamp) []const u8 {
        return if (s.dirty) "yes" else "no";
    }

    /// For a report's first line, after the commit: empty, or a warning
    /// that the tree had changes.
    pub fn note(s: Stamp) []const u8 {
        return if (s.dirty) ", uncommitted changes" else "";
    }

    /// `"date":"...","commit":"...","dirty":true` (no braces): the start
    /// of a page's data file.
    pub fn writeJson(s: Stamp, w: *std.Io.Writer) !void {
        try w.print("\"date\":\"{s}\",\"commit\":\"{s}\",\"dirty\":{s}", .{ s.date, s.commit, if (s.dirty) "true" else "false" });
    }
};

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

const router = @import("router");

/// The process environment through libc (the tools link it for the GPU loader), shaped as
/// router.locate wants: `get(name) ?[]const u8`.
const Env = struct {
    pub fn get(_: Env, name: []const u8) ?[]const u8 {
        var buf: [256]u8 = undefined;
        if (name.len >= buf.len) return null;
        @memcpy(buf[0..name.len], name);
        buf[name.len] = 0;
        return std.mem.span(std.c.getenv(buf[0..name.len :0]) orelse return null);
    }
};

/// Where histories and page data live: the data folder's results for neurons
/// (router.zig, found when the tool runs, so ZARBOR_RESULTS or ZARBOR_DATA
/// take effect at once), never the repository. Made on first use.
fn openRoot(io: std.Io) !std.Io.Dir {
    var buf: [4096]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&buf);
    const results = try router.locate(fba.allocator(), Env{}, "results");
    const root = try std.Io.Dir.path.join(fba.allocator(), &.{ results, "neurons" });
    return std.Io.Dir.cwd().createDirPathOpen(io, root, .{});
}

/// The text of `path` (relative to the results folder, e.g.
/// docs/history/tablecv.tsv), or "" when it does not exist yet.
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

/// The median of `vals` (sorted in place; NaN values left out). An even
/// count averages the two middle values; none gives NaN.
pub fn median(vals: []f64) f64 {
    var n: usize = 0;
    for (vals) |v| if (!std.math.isNan(v)) {
        vals[n] = v;
        n += 1;
    };
    if (n == 0) return std.math.nan(f64);
    const xs = vals[0..n];
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return if (n % 2 == 1) xs[n / 2] else (xs[n / 2 - 1] + xs[n / 2]) / 2;
}

/// `old` with its header `from` replaced by `to`, and `pad` (starting
/// with a tab) appended to every row under it: a history file gaining
/// columns. Text under any other header comes back as it is.
pub fn upgrade(arena: std.mem.Allocator, old: []const u8, from: []const u8, to: []const u8, pad: []const u8) ![]const u8 {
    if (!std.mem.startsWith(u8, old, from)) return old;
    var w: std.Io.Writer.Allocating = .init(arena);
    try w.writer.writeAll(to);
    var it = std.mem.splitScalar(u8, old[from.len..], '\n');
    while (it.next()) |line| if (line.len > 0) try w.writer.print("{s}{s}\n", .{ line, pad });
    return w.written();
}

test "median: odd, even, NaN left out, empty" {
    var a = [_]f64{ 3, 1, 2 };
    try std.testing.expectEqual(2, median(&a));
    var b = [_]f64{ 4, 1, 3, 2 };
    try std.testing.expectEqual(2.5, median(&b));
    var c = [_]f64{ std.math.nan(f64), 5, 1 };
    try std.testing.expectEqual(3, median(&c));
    var d = [_]f64{std.math.nan(f64)};
    try std.testing.expect(std.math.isNan(median(&d)));
}

test "upgrade: old rows padded under the new header; other text untouched" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try upgrade(arena.allocator(), "a\tb\n1\t2\n3\t4\n", "a\tb\n", "a\tb\tc\n", "\tnan");
    try std.testing.expectEqualStrings("a\tb\tc\n1\t2\tnan\n3\t4\tnan\n", got);
    try std.testing.expectEqualStrings("a\tb\tc\nx\n", try upgrade(arena.allocator(), "a\tb\tc\nx\n", "a\tb\n", "a\tb\tc\n", "\tnan"));
}
