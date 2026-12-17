// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The family's one version (D8): the number in build.zig.zon and the commit the build came
//! from, both filled in by the build (`build_info`). Every program answers `--version` through
//! `answer`, and every run record stores `number` and `commit`.

const std = @import("std");
const build_info = @import("build_info");

/// The family's version, from build.zig.zon.
pub const number: []const u8 = build_info.version;
/// `git describe --always --dirty` at build time ("unknown" outside a git checkout).
pub const commit: []const u8 = build_info.commit;

/// The one line every program prints for `--version`: `PROGRAM VERSION (COMMIT)`.
pub fn write(out: *std.Io.Writer, program: []const u8) std.Io.Writer.Error!void {
    try out.print("{s} {s} ({s})\n", .{ program, number, commit });
}

/// True when the arguments after the program name are exactly `--version`.
pub fn asked(args: []const []const u8) bool {
    return args.len == 1 and std.mem.eql(u8, args[0], "--version");
}

/// Every program calls this first: when its only argument is `--version`, prints the line to
/// stdout and exits 0; otherwise returns and the program goes on.
pub fn answer(init: std.process.Init, program: []const u8) void {
    // A slice on the arena: the no-allocation Args iterator does not compile on Windows. If the
    // arguments cannot be read here, the program's own argument reading meets the same error
    // and reports it, so returning loses nothing.
    const argv = init.minimal.args.toSlice(init.arena.allocator()) catch return;
    if (argv.len < 2 or !asked(argv[1..])) return;
    var buf: [256]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &buf);
    write(&w.interface, program) catch std.process.exit(1); // stdout gone: say so by the exit code
    w.interface.flush() catch std.process.exit(1);
    std.process.exit(0);
}
