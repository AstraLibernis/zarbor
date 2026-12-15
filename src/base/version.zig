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
    var it = std.process.Args.Iterator.init(init.minimal.args);
    _ = it.skip(); // the program's own path
    const first = it.next() orelse return;
    if (it.next() != null or !asked(&.{first})) return;
    var buf: [256]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &buf);
    write(&w.interface, program) catch std.process.exit(1); // stdout gone: say so by the exit code
    w.interface.flush() catch std.process.exit(1);
    std.process.exit(0);
}

test "asked: only a lone --version" {
    try std.testing.expect(asked(&.{"--version"}));
    try std.testing.expect(!asked(&.{}));
    try std.testing.expect(!asked(&.{ "--version", "x" }));
    try std.testing.expect(!asked(&.{"--version=1"}));
    try std.testing.expect(!asked(&.{"version"}));
}

test "write: program, number, commit on one line" {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try write(&w, "zarbor");
    const line = w.buffered();
    try std.testing.expect(std.mem.startsWith(u8, line, "zarbor "));
    try std.testing.expect(std.mem.find(u8, line, number) != null);
    try std.testing.expect(std.mem.endsWith(u8, line, ")\n"));
}
