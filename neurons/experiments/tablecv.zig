// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A network on a raw table, scored like the trees (docs/archive/PLAN-2026-12-15.md E3): the
//! table goes through `zneuro.table` untouched, and the share of rows
//! classified right is measured on five parts dealt exactly as zarbor's
//! `cv` deals them (each class separately, seed 1), so the two can be read
//! side by side. For each part the encoding is fitted on the other four
//! only; a value the part holds that those never showed lands on "other".
//!
//! Four ways to hand over the same table: every column or without the text
//! columns that have more than 255 values (zarbor's own limit), and the
//! number columns as they are or also cut into 8 bins. The network and the
//! training method are the library's defaults (two walls of 64, a tenth of
//! the training rows held back for early stopping), from three starts.
//!
//!   zig build neurons-tablecv && zig-out/bin/tablecv TABLE.csv LABEL [--dry] [--runs=DIR|off]
//!
//! Each setup and start leaves a run record (zarbor's docs/runs.md) in ./runs or DIR: every
//! row out of fold, SHAP and permutation importance per table column, first-layer weights.

const std = @import("std");
const zn = @import("zneuro");
const cli_args = @import("args");
const version = @import("version");
const tb = zn.table;
const history = @import("history.zig");
// The harness lives in the library (src/table/table_cv.zig); these names keep this file's code as it was.
const table_cv = zn.table_cv;
const n_folds = table_cv.n_folds;
const classNumbers = table_cv.classNumbers;
const crossValidate = table_cv.crossValidate;

const header = "date\tcommit\tdirty\ttable\trows\tsetup\tstart\tinputs\tright\tfold_sd\tsecs\n";
const history_path = "docs/history/tablecv.tsv";

const starts = 3;

const Setup = struct { name: []const u8, max_levels: u32, bins: u32, fourier: u32 = 0 };
const setups = [_]Setup{
    .{ .name = "every column", .max_levels = 65_000, .bins = 0 },
    .{ .name = "every column, numbers also in 8 bins", .max_levels = 65_000, .bins = 8 },
    .{ .name = "without text columns over 255 values", .max_levels = 255, .bins = 0 },
    .{ .name = "without those, numbers also in 8 bins", .max_levels = 255, .bins = 8 },
};

pub fn main(init: std.process.Init) !void {
    version.answer(init, "tablecv");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var dry = false;
    var runs_arg: ?[]const u8 = null;
    var fold_seed: u64 = 1;
    var drop: std.ArrayList([]const u8) = .empty;
    var bins: ?u32 = null;
    var fourier: ?u32 = null;
    // After each record: where it is wrong (src/base/errmap.zig), one line and errors.csv.
    var errors_on = true;
    var bad = args.len < 3;
    if (!bad) for (args[3..]) |raw| {
        // --key=value and --flag (base args); the words below are the option without its dashes.
        const a = cli_args.option(raw) orelse {
            bad = true;
            continue;
        };
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
        } else if (std.mem.startsWith(u8, a, "runs=")) {
            runs_arg = a["runs=".len..];
        } else if (std.mem.startsWith(u8, a, "fold_seed=")) {
            fold_seed = std.fmt.parseInt(u64, a["fold_seed=".len..], 10) catch {
                bad = true;
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "drop=")) {
            try drop.append(arena, a["drop=".len..]);
        } else if (std.mem.startsWith(u8, a, "bins=")) {
            bins = std.fmt.parseInt(u32, a["bins=".len..], 10) catch {
                bad = true;
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "fourier=")) {
            fourier = std.fmt.parseInt(u32, a["fourier=".len..], 10) catch {
                bad = true;
                continue;
            };
        } else if (std.mem.eql(u8, a, "errors=off")) {
            errors_on = false;
        } else bad = true;
    };
    if (bad) {
        try out.print(
            \\usage: tablecv TABLE.csv LABEL [--dry] [--runs=DIR|off] [--fold_seed=N] [--drop=COLUMN]...
            \\         [--errors=off]   (after each record: where it is wrong, one line + errors.csv)
            \\         [--bins=N] [--fourier=N]   (either: one setup, text columns over 255 values left
            \\                                   out, numbers also in N bins, F Fourier bands)
            \\
        , .{});
        try out.flush();
        std.process.exit(2);
    }
    var frame = try tb.readFile(gpa, io, args[1], null);
    defer frame.deinit();
    const class = try classNumbers(arena, &frame, args[2]);
    const fold = try tb.folds(arena, class, n_folds, fold_seed);
    var most: usize = 0;
    var counts: [64]usize = @splat(0);
    for (class) |c| counts[@trunc(c)] += 1;
    for (counts) |c| most = @max(most, c);

    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const stamp = try history.stampNow(arena, io);
    const name = std.Io.Dir.path.basename(std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(args[1]) orelse "") orelse "");
    const n_starts: usize = if (dry) 1 else starts;
    // `bins=` / `fourier=`: one setup of those instead of the four.
    const chosen: []const Setup = if (bins == null and fourier == null) &setups else &.{.{
        .name = try arena.print("without text columns over 255 values, {d} bins, {d} Fourier bands", .{ bins orelse 0, fourier orelse 0 }),
        .max_levels = 255,
        .bins = bins orelse 0,
        .fourier = fourier orelse 0,
    }};
    try out.print("# A network on the raw table {s} ({s}), answer {s}\n\n{d} rows, {d} columns; the same answer for every row is {d:.2}% right. Five parts dealt as zarbor's cv deals them (fold seed {d}); {d} start{s} each; {s}, {s}{s}.\n\n| what the network is given | inputs | right, mean of the starts | least to most | spread between parts | on its own training rows | s per start |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{
        args[1], name, args[2], frame.n_rows, frame.names.len, 100 * @as(f64, @floatFromInt(most)) / @as(f64, @floatFromInt(frame.n_rows)), fold_seed, n_starts, if (n_starts == 1) "" else "s", stamp.date, stamp.commit, stamp.note(),
    });
    try out.flush();
    var lines: std.Io.Writer.Allocating = .init(arena);
    // Run records (zarbor's docs/runs.md), one per setup and start: to ./runs, or `runs=DIR`;
    // `runs=off` writes none.
    var rec_flags: zn.runrec.Flags = .{};
    if (runs_arg) |dir| {
        if (std.mem.eql(u8, dir, "off")) rec_flags.off = true else rec_flags.runs = dir;
    }
    var ids: zn.runrec.Ids = .{ .gpa = gpa };
    defer ids.deinit();
    for (chosen) |setup| {
        var lo: f64 = 1;
        var hi: f64 = 0;
        var mean: f64 = 0;
        var sd: f64 = 0;
        var secs: f64 = 0;
        var in_mean: f64 = 0;
        var inputs: u32 = 0;
        for (0..n_starts) |start| {
            var recipe: zn.recipe.Recipe = .{ .seed = start + 1, .fourier = setup.fourier };
            if (dry) recipe.steps = 300;
            const t0 = std.Io.Clock.awake.now(io);
            // One run record per setup and start: the flags that make it, as a command line.
            var rec_args: std.ArrayList([]const u8) = .empty;
            try rec_args.appendSlice(arena, &.{
                args[1],                                                   "--label",  args[2],
                "--max-levels",                                            try arena.print("{d}", .{setup.max_levels}), "--bins",
                try arena.print("{d}", .{setup.bins}),                     "--seed",   try arena.print("{d}", .{start + 1}),
                "--steps",                                                 try arena.print("{d}", .{recipe.steps}),
                "--fold-seed",                                             try arena.print("{d}", .{fold_seed}),
                "--fourier",                                               try arena.print("{d}", .{setup.fourier}),
            });
            for (drop.items) |d| try rec_args.appendSlice(arena, &.{ "--drop", d });
            var rec = try zn.runrec.begin(gpa, io, arena, rec_flags, "zneuro-tablecv", rec_args.items, args[1], null, version.number, version.commit);
            defer if (rec) |*r| r.deinit();
            var col: ?zn.runrec.Collector = if (rec) |*r| try .init(gpa, r, rec_flags, &ids) else null;
            defer if (col) |*c| c.deinit();
            const s = try crossValidate(gpa, io, &frame, fold, .{ .label = args[2], .drop = drop.items, .bins = setup.bins, .max_levels = setup.max_levels }, recipe, .{ .pool = pool }, if (col) |*c| c else null, rec_flags.background);
            if (rec) |*r| {
                try col.?.finish();
                try r.putStruct("recipe", recipe);
                try r.put("setup", setup.name);
                try r.putf("folds", "{d}", .{n_folds});
                try r.putf("fold_seed", "{d}", .{fold_seed});
                for (s.fold, 0..) |v, k| try r.putf(try arena.print("score.fold.{d}", .{k}), "{d}", .{v});
                try r.putf("score.oof", "{d}", .{s.share()});
                try r.putf("score.train", "{d}", .{s.trainShare()});
                try r.finish(.{ .label = args[2], .model = "network", .metric = "accuracy", .score = s.share(), .sample = "out", .rows = frame.n_rows });
                try out.print("record {s}\n", .{r.path});
                if (errors_on) try zn.errors_records.afterRecord(gpa, io, out, r.path);
            }
            const took = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
            lo = @min(lo, s.share());
            hi = @max(hi, s.share());
            mean += s.share() / @as(f64, @floatFromInt(n_starts));
            sd += s.foldSd() / @as(f64, @floatFromInt(n_starts));
            secs += took / @as(f64, @floatFromInt(n_starts));
            in_mean += s.trainShare() / @as(f64, @floatFromInt(n_starts));
            inputs = s.inputs;
            try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{s}\t{d}\t{d}\t{d:.5}\t{d:.5}\t{d:.2}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), name, frame.n_rows, if (fold_seed == 1) setup.name else try arena.print("{s} (fold seed {d})", .{ setup.name, fold_seed }), start + 1, s.inputs, s.share(), s.foldSd(), took });
        }
        try out.print("| {s} | {d} | {d:.2}% | {d:.2} to {d:.2} | {d:.2} | {d:.2}% (gap {d:.2}) | {d:.1} |\n", .{ setup.name, inputs, 100 * mean, 100 * lo, 100 * hi, 100 * sd, 100 * in_mean, 100 * (in_mean - mean), secs });
        try out.flush();
    }
    if (dry) return;
    const old = try history.read(arena, io, history_path);
    try history.write(io, history_path, header, old, lines.written());
    try out.print("\nHistory: {s}\n", .{history_path});
    try out.flush();
}
