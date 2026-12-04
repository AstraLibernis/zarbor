// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `compare`: the family's engines on the same table and the same folds, side by side
//! (docs/PLAN.md section 8, F3). It works through run records (docs/runs.md), so it compares
//! whatever wrote one.
//!
//!     compare records DIR...     run records, or folders of them, made earlier

const std = @import("std");
const load = @import("load.zig");
const scores = @import("scores.zig");

const usage =
    \\usage: compare records DIR...
    \\
    \\  DIR   a run record (a folder with run.csv and predictions.csv) or a folder of records
    \\
    \\Records must be of one data file and answer column, with the same folds under each fold
    \\seed; anything else is refused with the reason.
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &stdout.interface;

    if (args.len < 3 or !std.mem.eql(u8, args[1], "records")) {
        var err_buf: [1024]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(io, &err_buf);
        try stderr.interface.writeAll(usage);
        try stderr.interface.flush();
        std.process.exit(2);
    }
    var problem: load.Problem = .{};
    const loaded = load.load(init.gpa, arena, io, args[2..], &problem) catch |e| switch (e) {
        error.Refused => {
            std.log.err("compare: {s}", .{problem.text});
            std.process.exit(1);
        },
        else => return e,
    };
    const table = try scores.measure(init.gpa, arena, &loaded);
    try scores.write(out, &loaded, &table);
    try out.flush();
}

test {
    _ = load;
    _ = scores;
}
