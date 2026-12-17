// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zarbor — the CLI: fit gradient-boosted trees, a random forest or a linear
//! model on a CSV (`train`, the default command), and `predict`, `blend`,
//! `info`, `profile`, `cv`, `tune`.
//!
//! For train, cv and tune every field of `Config` is exposed as `--field=value`
//! by comptime reflection (`config.applyFlag`), so those flags and the struct
//! cannot drift apart.

const std = @import("std");
const version = @import("version");
const train = @import("train.zig");
const score = @import("score.zig");
const info = @import("info.zig");
const profile = @import("profile.zig");
const cv = @import("cv.zig");
const tune = @import("tune.zig");
const explain = @import("explain.zig");

pub const usage = @import("usage.zig").usage;

pub fn main(init: std.process.Init) !void {
    version.answer(init, "zarbor");
    const gpa = init.gpa;
    const io = init.io;

    var out_buf: [16 * 1024]u8 = undefined;
    var fw = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &fw.interface;

    // Subcommand dispatch. A bare CSV path still means "train", so every
    // existing invocation keeps working.
    // A slice on the arena: the no-allocation Args iterator does not compile on Windows.
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len > 1) {
        const first = argv[1];
        if (std.mem.eql(u8, first, "predict")) return score.run(init, gpa, out, .predict);
        if (std.mem.eql(u8, first, "blend")) return score.run(init, gpa, out, .blend);
        if (std.mem.eql(u8, first, "info")) return info.run(init, gpa, out);
        if (std.mem.eql(u8, first, "profile")) return profile.run(init, gpa, out);
        if (std.mem.eql(u8, first, "cv")) return cv.run(init, gpa, out);
        if (std.mem.eql(u8, first, "tune")) return tune.run(init, gpa, out);
        if (std.mem.eql(u8, first, "explain")) return explain.run(init, gpa, out);
    }
    return train.run(init, gpa, out);
}
