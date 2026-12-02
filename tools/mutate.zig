// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Mutation check for every part of the family: apply one textual break, run that part's tests
//! with a time limit, restore the file. "SURVIVED" means no test noticed the break.
//!
//!     zig build mutate -- <file> <old> <new> <label>           (trees; paths from the root)
//!     zig build neurons-mutate -- <file> <old> <new> <label>   (paths below neurons/)
//!     zig build audit-mutate -- <file> <old> <new> <label>     (paths below audit/)
//!
//! The first occurrence of <old> in <file> is replaced by <new>, the part's test step runs for
//! at most its limit, and the file gets its original bytes back. build.zig puts the step and
//! the limit in front of the user's arguments: `mutate <step> <limit-seconds> <file> ...`.

const std = @import("std");

/// Waits for `done`; when `limit_seconds` pass first, kills the tests' whole process group and
/// returns true.
fn watchdog(io: std.Io, group: std.posix.pid_t, done: *std.Io.Event, limit_seconds: u32) bool {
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

fn runTests(io: std.Io, test_step: []const u8, limit_seconds: u32) !Outcome {
    // Its own process group, so a test binary that hangs is killed with the `zig build` above it.
    // Every part is built by the repository's one build (build.zig at the root, found from a
    // part's folder by `zig build`'s upward search).
    var child = try std.process.spawn(io, .{ .argv = &.{ "zig", "build", test_step }, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore, .pgid = 0 });
    const group = child.id orelse return error.NoChildId;
    var done: std.Io.Event = .unset;
    var timer = try io.concurrent(watchdog, .{ io, group, &done, limit_seconds });
    const term = try child.wait(io);
    done.set(io);
    if (timer.await(io)) return .timeout;
    return if (term == .exited and term.exited == 0) .survived else .killed;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 7) {
        std.log.err("usage: zig build [<part>-]mutate -- <file> <old> <new> <label>", .{});
        std.process.exit(2);
    }
    const test_step = args[1];
    const limit_seconds = std.fmt.parseInt(u32, args[2], 10) catch {
        std.log.err("mutate: limit '{s}' is not whole seconds (build.zig passes it)", .{args[2]});
        std.process.exit(2);
    };
    const path = args[3];
    const old = args[4];
    const new = args[5];
    const label = args[6];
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
    const outcome = runTests(io, test_step, limit_seconds);
    try cwd.writeFile(io, .{ .sub_path = path, .data = text });
    try out.print("{s}{s}\n", .{ switch (try outcome) {
        .survived => "SURVIVED: ",
        .killed => "killed:   ",
        .timeout => "killed (timeout): ",
    }, label });
}
