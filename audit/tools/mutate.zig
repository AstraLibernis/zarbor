// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Mutation check: apply one textual break, run the tests with a time limit, restore the file.
//! "SURVIVED" means no test noticed the break.
//!
//!     zig build mutate -- <file> <old> <new> <label>
//!
//! The first occurrence of <old> in <file> (a path from the repository root) is replaced by
//! <new>, `zig build test` runs for at most 30 s, and the file gets its original bytes back.

const std = @import("std");

const limit_seconds = 30;

/// Waits for `done`; when the limit passes first, kills the tests' whole process group and
/// returns true.
fn watchdog(io: std.Io, group: std.posix.pid_t, done: *std.Io.Event) bool {
    done.waitTimeout(io, .{ .duration = .{ .raw = .fromSeconds(limit_seconds), .clock = .awake } }) catch |e| switch (e) {
        error.Canceled => return false,
        error.Timeout => {
            std.posix.kill(-group, .KILL) catch {}; // zsnag:ok already gone is the only way this fails
            return true;
        },
    };
    return false;
}

const Outcome = enum { survived, killed, timeout };

fn runTests(io: std.Io) !Outcome {
    // Its own process group, so a test binary that hangs is killed with the `zig build` above it.
    // audit is built by the repository's one build (build.zig at the root, found from audit/ by
    // `zig build`'s upward search), where its tests are the step `audit-test`.
    var child = try std.process.spawn(io, .{ .argv = &.{ "zig", "build", "audit-test" }, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore, .pgid = 0 });
    const group = child.id orelse return error.NoChildId;
    var done: std.Io.Event = .unset;
    var timer = try io.concurrent(watchdog, .{ io, group, &done });
    const term = try child.wait(io);
    done.set(io);
    if (timer.await(io)) return .timeout;
    return if (term == .exited and term.exited == 0) .survived else .killed;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 5) {
        std.log.err("usage: zig build mutate -- <file> <old> <new> <label>", .{});
        std.process.exit(2);
    }
    const path = args[1];
    const old = args[2];
    const new = args[3];
    const label = args[4];
    var buf: [256]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &stdout.interface;
    defer out.flush() catch {}; // zsnag:ok nothing to do when stdout is closed

    const cwd = std.Io.Dir.cwd();
    const original = cwd.readFileAlloc(io, path, arena, .limited(64 << 20)) catch null;
    const at = if (original) |text| std.mem.find(u8, text, old) else null;
    if (original == null or at == null or old.len == 0) {
        try out.print("SETUP FAIL: {s}\n", .{label});
        return;
    }
    const text = original.?;
    const broken = try std.mem.concat(arena, u8, &.{ text[0..at.?], new, text[at.? + old.len ..] });
    try cwd.writeFile(io, .{ .sub_path = path, .data = broken });
    const outcome = runTests(io);
    try cwd.writeFile(io, .{ .sub_path = path, .data = text });
    try out.print("{s}{s}\n", .{ switch (try outcome) {
        .survived => "SURVIVED: ",
        .killed => "killed:   ",
        .timeout => "killed (timeout): ",
    }, label });
}
