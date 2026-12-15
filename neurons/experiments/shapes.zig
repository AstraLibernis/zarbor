// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Does a network's shape change how it thinks on a table? (docs/archive/PLAN-2026-12-15.md "Shapes on a
//! table"). Each shape is trained on the five parts zarbor's `cv` deals (tablecv's
//! `crossValidate`, the encoding fitted on the other four each time), from three starts, and
//! every shape and start leaves a run record (zarbor's docs/runs.md): every row out of fold,
//! permutation importance per table column, SHAP per column for the first start, first-layer
//! weights. The records say how each shape scores and what it relies on; reading them across
//! shapes says whether shape changes either.
//!
//! The columns are tablecv's setup "without text columns over 255 values". Blocks (conv) and
//! grids need neighbours, which a table row does not have: one block shape over the inputs laid
//! out in a line is the control.
//!
//!   zig build neurons-shapes && zig-out/bin/shapes TABLE.csv LABEL --runs=DIR [--dry]

const std = @import("std");
const zn = @import("zneuro");
const cli_args = @import("args");
const version = @import("version");
const history = @import("history.zig");
const tablecv = zn.table_cv; // the harness (src/table/table_cv.zig)
const tb = zn.table;

const header = "date\tcommit\tdirty\ttable\tshape\tstart\tinputs\tright\tfold_sd\tsecs\n";
const history_path = "docs/history/shapes.tsv";
const starts = 3;

pub const Shape = struct { name: []const u8, r: zn.recipe.Recipe };

pub const shapes = [_]Shape{
    .{ .name = "linear (no hidden layer)", .r = .{ .layers = &.{} } },
    .{ .name = "1 x 4", .r = .{ .layers = &.{4} } },
    .{ .name = "1 x 16", .r = .{ .layers = &.{16} } },
    .{ .name = "1 x 64", .r = .{ .layers = &.{64} } },
    .{ .name = "1 x 256", .r = .{ .layers = &.{256} } },
    .{ .name = "2 x 64 (default)", .r = .{} },
    .{ .name = "2 x 256", .r = .{ .layers = &.{ 256, 256 } } },
    .{ .name = "4 x 16 (deep, narrow)", .r = .{ .layers = &.{ 16, 16, 16, 16 } } },
    .{ .name = "4 x 64 (deep)", .r = .{ .layers = &.{ 64, 64, 64, 64 } } },
    .{ .name = "funnel 128, 32, 8", .r = .{ .layers = &.{ 128, 32, 8 } } },
    .{ .name = "2 x 64, tanh", .r = .{ .act = .tanh } },
    .{ .name = "2 x 64, elu", .r = .{ .act = .elu } },
    .{ .name = "2 x 64, dropout 0.3", .r = .{ .optimizer = .{ .dropout = 0.3 } } },
    .{ .name = "2 x 64, weight decay 0.1", .r = .{ .optimizer = .{ .weight_decay = 0.1 } } },
    .{ .name = "2 x 64, ensemble of 5", .r = .{ .ensemble = 5 } },
    .{ .name = "2 x 64, Fourier 2 bands", .r = .{ .fourier = 2 } },
    .{ .name = "blocks 8, 8 on the inputs in a line, then 64", .r = .{ .blocks = &.{ 8, 8 }, .layers = &.{64} } },
};

pub fn main(init: std.process.Init) !void {
    version.answer(init, "shapes");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    var dry = false;
    var runs: ?[]const u8 = null;
    var bad = args.len < 4;
    if (!bad) for (args[3..]) |raw| {
        // --key=value and --flag (base args); the words below are the option without its dashes.
        const a = cli_args.option(raw) orelse {
            bad = true;
            continue;
        };
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
        } else if (std.mem.startsWith(u8, a, "runs=")) {
            runs = a["runs=".len..];
        } else bad = true;
    };
    if (bad or runs == null) {
        try out.print("usage: shapes TABLE.csv LABEL --runs=DIR [--dry]\n", .{});
        try out.flush();
        std.process.exit(2);
    }
    var frame = try tb.readFile(gpa, io, args[1], null);
    defer frame.deinit();
    const class = try tablecv.classNumbers(arena, &frame, args[2]);
    const fold = try tb.folds(arena, class, tablecv.n_folds, 1);
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const stamp = try history.stampNow(arena, io);
    const name = std.Io.Dir.path.basename(std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(args[1]) orelse "") orelse "");
    const n_starts: usize = if (dry) 1 else starts;
    const opt: tb.Options = .{ .label = args[2], .max_levels = 255 };

    try out.print("# Network shapes on {s}, answer {s}\n\n{d} rows; five parts as zarbor's cv; {d} start{s}; {s}, {s}{s}. Records: {s}\n\n| shape | right, mean of starts | least to most | spread between parts | s per start |\n| --- | ---: | ---: | ---: | ---: |\n", .{
        args[1], args[2], frame.n_rows, n_starts, if (n_starts == 1) "" else "s", stamp.date, stamp.commit, stamp.note(), runs.?,
    });
    try out.flush();
    var ids: zn.runrec.Ids = .{ .gpa = gpa };
    defer ids.deinit();
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (shapes) |shape| {
        var lo: f64 = 1;
        var hi: f64 = 0;
        var mean: f64 = 0;
        var sd: f64 = 0;
        var secs: f64 = 0;
        for (0..n_starts) |start| {
            var recipe = shape.r;
            recipe.seed = start + 1;
            if (dry) recipe.steps = 300;
            // SHAP for the first start only: the costly part, and one start says how a shape
            // spreads its attention; every start gets permutation importance.
            const flags: zn.runrec.Flags = .{ .runs = runs, .shap = start == 0 };
            const rec_args = [_][]const u8{
                args[1],    "--label", args[2],
                "--shape",  shape.name, "--max-levels",
                "255",      "--seed",  try arena.print("{d}", .{start + 1}),
                "--steps",  try arena.print("{d}", .{recipe.steps}),
            };
            var rec = try zn.runrec.begin(gpa, io, arena, flags, "zneuro-shapes", &rec_args, args[1], null, version.number, version.commit);
            defer if (rec) |*r| r.deinit();
            var col: zn.runrec.Collector = try .init(gpa, &rec.?, flags, &ids);
            defer col.deinit();
            const t0 = std.Io.Clock.awake.now(io);
            const s = try tablecv.crossValidate(gpa, io, &frame, fold, opt, recipe, .{ .pool = pool }, &col, flags.background);
            const took = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
            try col.finish();
            const r = &rec.?;
            try r.put("shape", shape.name);
            try r.putStruct("recipe", recipe);
            try r.putf("recipe.layers", "{any}", .{recipe.layers});
            try r.putf("recipe.blocks", "{any}", .{recipe.blocks});
            try r.putf("folds", "{d}", .{tablecv.n_folds});
            try r.putf("fold_seed", "{d}", .{1});
            for (s.fold, 0..) |v, k| try r.putf(try arena.print("score.fold.{d}", .{k}), "{d}", .{v});
            try r.putf("score.oof", "{d}", .{s.share()});
            try r.finish(.{ .label = args[2], .model = shape.name, .metric = "accuracy", .score = s.share(), .sample = "out", .rows = frame.n_rows });
            lo = @min(lo, s.share());
            hi = @max(hi, s.share());
            mean += s.share() / @as(f64, @floatFromInt(n_starts));
            sd += s.foldSd() / @as(f64, @floatFromInt(n_starts));
            secs += took / @as(f64, @floatFromInt(n_starts));
            try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{s}\t{d}\t{d}\t{d:.5}\t{d:.5}\t{d:.2}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), name, shape.name, start + 1, s.inputs, s.share(), s.foldSd(), took });
        }
        try out.print("| {s} | {d:.2}% | {d:.2} to {d:.2} | {d:.2} | {d:.1} |\n", .{ shape.name, 100 * mean, 100 * lo, 100 * hi, 100 * sd, secs });
        try out.flush();
    }
    if (dry) return;
    const old = try history.read(arena, io, history_path);
    try history.write(io, history_path, header, old, lines.written());
    try out.print("\nHistory: {s}\n", .{history_path});
    try out.flush();
}

test "every shape builds a network on a small table" {
    const a = std.testing.allocator;
    for (shapes) |shape| {
        var r = shape.r;
        if (r.blocks.len > 0) r.grid = .{ .h = 1, .w = 7, .c = 1 };
        const groups = [_]zn.spec.Group{.{ .start = 0, .len = 2 }};
        const s = try zn.recipe.specFor(a, r, .{ .softmax_groups = &groups }, 7, 2);
        a.free(s.layers);
    }
}
