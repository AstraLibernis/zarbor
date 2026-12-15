// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro errors RECORD...`: where a model is wrong, from its run records. The work is in
//! src/base/errmap.zig, `zneuro.errors_records` (also called after each record by tablecv and hubgroups); this file
//! only reads the command line.

const std = @import("std");
const zneuro = @import("zneuro");
const cli_args = @import("args");

pub const usage =
    \\usage: zneuro errors RECORD_DIR... [--table=FILE] [--key=COLUMN[/STOP]]... [--skip=COLUMN]...
    \\                     [--bins=8] [--nulls=5] [--top=10] [--out=FILE.csv] [--page=FILE.html]
    \\  --page=FILE.html: a heatmap page (every column against every other, click for the cells)
    \\  Where a model is wrong: its out-of-fold mistakes grouped by every column, every pair of
    \\  columns (numbers in BINS equal-count bins) and each named key (rows with the same text,
    \\  cut before STOP: --key=Name/, is a surname). Two measures, each with z (how sure: the
    \\  analysis-of-variance F test over the cells, as a normal score) and explains (how useful:
    \\  the share of the error a row's cell-mates could account for):
    \\    together  inside a cell, the model is wrong the same way (what a hub can read)
    \\    bunching  more wrong answers than the model expected gather in some cells (an error
    \\              heatmap, less the model's own doubt: wrong minus min(chance, 1 - chance))
    \\  Records with the same fold seed are averaged (several starts); different fold seeds are
    \\  measured apart and a grouping ranks by its lowest z. Chance bar: the best z any grouping
    \\  reaches with the leftovers shuffled across rows (NULLS times). --table=FILE: group by this
    \\  file's columns instead of the data file the records name (same rows, same order).
    \\
;

pub fn run(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    var dirs: std.ArrayList([]const u8) = .empty;
    var keys: std.ArrayList([]const u8) = .empty;
    var skips: std.ArrayList([]const u8) = .empty;
    var opt: zneuro.errors_records.Options = .{};
    var it: cli_args.SliceIterator = .init(args);
    while (it.next()) |arg| switch (arg) {
        .positional => |a| try dirs.append(arena, a),
        .bare => |k| {
            const known = for ([_][]const u8{ "table", "key", "skip", "out", "page", "bins", "nulls", "top" }) |n| {
                if (std.mem.eql(u8, k, n)) break true;
            } else false;
            if (known) return cli_args.missingValue(out, k);
            try out.writeAll(usage);
            return error.Usage;
        },
        .flag => |f| {
            const k = f.key;
            const v = f.val;
            if (std.mem.eql(u8, k, "table")) {
                opt.table_path = v;
            } else if (std.mem.eql(u8, k, "key")) {
                try keys.append(arena, v);
            } else if (std.mem.eql(u8, k, "skip")) {
                try skips.append(arena, v);
            } else if (std.mem.eql(u8, k, "out")) {
                opt.out_path = v;
            } else if (std.mem.eql(u8, k, "page")) {
                opt.page_path = v;
            } else if (std.mem.eql(u8, k, "bins")) {
                opt.bins = try std.fmt.parseInt(u32, v, 10);
            } else if (std.mem.eql(u8, k, "nulls")) {
                opt.nulls = try std.fmt.parseInt(u32, v, 10);
            } else if (std.mem.eql(u8, k, "top")) {
                opt.top = try std.fmt.parseInt(usize, v, 10);
            } else {
                try out.writeAll(usage);
                return error.Usage;
            }
        },
    };
    if (dirs.items.len == 0 or opt.bins < 2) {
        try out.writeAll(usage);
        return error.Usage;
    }
    opt.keys = keys.items;
    opt.skips = skips.items;
    _ = try zneuro.errors_records.report(init.gpa, arena, init.io, out, dirs.items, opt);
}
