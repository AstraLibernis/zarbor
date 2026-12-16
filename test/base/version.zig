// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of the base module `version` (src/base/version.zig), reached by name (W3).

const std = @import("std");
const version = @import("version");
const number = version.number;
const commit = version.commit;
const write = version.write;
const asked = version.asked;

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
