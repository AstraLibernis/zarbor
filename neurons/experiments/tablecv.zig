// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A network on a raw table, scored like the trees (docs/PLAN.md E3): the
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
//!   zig build tablecv && zig-out/bin/tablecv TABLE.csv LABEL [dry] [runs=DIR|off]
//!
//! Each setup and start leaves a run record (zarbor's docs/runs.md) in ./runs or DIR: every
//! row out of fold, SHAP and permutation importance per table column, first-layer weights.

const std = @import("std");
const zn = @import("zneuro");
const build_options = @import("build_options");
const tb = zn.table;
const history = @import("history.zig");

const header = "date\tcommit\tdirty\ttable\trows\tsetup\tstart\tinputs\tright\tfold_sd\tsecs\n";
const history_path = "docs/history/tablecv.tsv";

pub const n_folds = 5;
const starts = 3;

const Setup = struct { name: []const u8, max_levels: u32, bins: u32, fourier: u32 = 0 };
const setups = [_]Setup{
    .{ .name = "every column", .max_levels = 65_000, .bins = 0 },
    .{ .name = "every column, numbers also in 8 bins", .max_levels = 65_000, .bins = 8 },
    .{ .name = "without text columns over 255 values", .max_levels = 255, .bins = 0 },
    .{ .name = "without those, numbers also in 8 bins", .max_levels = 255, .bins = 8 },
};

pub const Score = struct {
    /// Rows classified right, over every part.
    right: usize = 0,
    rows: usize = 0,
    /// Share right in each part.
    fold: [n_folds]f64 = @splat(0),
    /// Inputs the first part's encoding gave.
    inputs: u32 = 0,
    /// Each part's network scored on the rows it trained on (its early-stopping tenth
    /// included): far above `share` means it memorised.
    train_right: usize = 0,
    train_rows: usize = 0,

    pub fn share(s: Score) f64 {
        return @as(f64, @floatFromInt(s.right)) / @as(f64, @floatFromInt(s.rows));
    }

    pub fn trainShare(s: Score) f64 {
        return @as(f64, @floatFromInt(s.train_right)) / @as(f64, @floatFromInt(s.train_rows));
    }

    /// Standard deviation of the parts' shares.
    pub fn foldSd(s: Score) f64 {
        var mean: f64 = 0;
        for (s.fold) |f| mean += f / n_folds;
        var sq: f64 = 0;
        for (s.fold) |f| sq += (f - mean) * (f - mean);
        return @sqrt(sq / n_folds);
    }
};

/// Each row's class as a number, the classes in sorted order (zarbor's
/// numbering, so the parts come out as zarbor's). Caller frees.
pub fn classNumbers(gpa: std.mem.Allocator, f: *const tb.Frame, label: []const u8) ![]f32 {
    const rows = try tb.allRows(gpa, f.n_rows);
    defer gpa.free(rows);
    // No input columns needed: only the answer.
    const every = try gpa.alloc([]const u8, f.names.len);
    defer gpa.free(every);
    for (every, f.names) |*e, name| e.* = name;
    var t = try tb.Table.fit(gpa, f, rows, .{ .label = label, .drop = every });
    defer t.deinit(gpa);
    const n = t.classes.len;
    const rank = try gpa.alloc(f32, n);
    defer gpa.free(rank);
    for (t.classes, rank) |c, *r| {
        var below: f32 = 0;
        for (t.classes) |other| below += @floatFromInt(@intFromBool(std.mem.lessThan(u8, other, c)));
        r.* = below;
    }
    const y = try gpa.alloc(f32, rows.len * n);
    defer gpa.free(y);
    try t.targets(gpa, f, rows, y);
    const out = try gpa.alloc(f32, rows.len);
    for (out, 0..) |*o, i| o.* = rank[std.mem.findMax(f32, y[i * n ..][0..n])];
    return out;
}

/// Trains on four parts and scores the fifth, for each part in turn. With `col`, each part's
/// network goes into a run record, explained on the part it did not train on against
/// `background` of its training rows.
pub fn crossValidate(gpa: std.mem.Allocator, io: std.Io, f: *const tb.Frame, fold: []const u32, opt: tb.Options, recipe: zn.recipe.Recipe, where: zn.recipe.Where, col: ?*zn.runrec.Collector, background: usize) !Score {
    var score: Score = .{};
    var train_rows: std.ArrayList(u32) = .empty;
    defer train_rows.deinit(gpa);
    var held_rows: std.ArrayList(u32) = .empty;
    defer held_rows.deinit(gpa);
    for (0..n_folds) |k| {
        train_rows.clearRetainingCapacity();
        held_rows.clearRetainingCapacity();
        for (fold, 0..) |part, row| try (if (part == k) &held_rows else &train_rows).append(gpa, @intCast(row));
        var t = try tb.Table.fit(gpa, f, train_rows.items, opt);
        defer t.deinit(gpa);
        const w = t.width();
        const n_out = t.outputs();
        if (k == 0) score.inputs = w;
        const x = try gpa.alloc(f32, train_rows.items.len * w);
        defer gpa.free(x);
        const y = try gpa.alloc(f32, train_rows.items.len * n_out);
        defer gpa.free(y);
        try t.apply(gpa, f, train_rows.items, x);
        try t.targets(gpa, f, train_rows.items, y);
        const groups = [_]zn.spec.Group{.{ .start = 0, .len = n_out }};
        // Blocks on a table with no grid: the inputs in a line (1 x inputs x 1). Its width is
        // this part's encoding's, so it is set here. A table has no neighbours; this is the
        // control that shows it (experiments/shapes.zig).
        var r = recipe;
        if (r.blocks.len > 0 and r.grid == null) r.grid = .{ .h = 1, .w = w, .c = 1 };
        var tr = try zn.recipe.train(gpa, io, r, .{ .softmax_groups = &groups }, x, y, w, n_out, train_rows.items.len, where);
        defer tr.deinit(gpa);
        {
            const nt = train_rows.items.len;
            const pt = try gpa.alloc(f32, nt * n_out);
            defer gpa.free(pt);
            try tr.predict(gpa, x, nt, pt);
            for (0..nt) |i| score.train_right += @intFromBool(std.mem.findMax(f32, pt[i * n_out ..][0..n_out]) == std.mem.findMax(f32, y[i * n_out ..][0..n_out]));
            score.train_rows += nt;
        }

        const n_held = held_rows.items.len;
        const xh = try gpa.alloc(f32, n_held * w);
        defer gpa.free(xh);
        const yh = try gpa.alloc(f32, n_held * n_out);
        defer gpa.free(yh);
        const pred = try gpa.alloc(f32, n_held * n_out);
        defer gpa.free(pred);
        try t.apply(gpa, f, held_rows.items, xh);
        try t.targets(gpa, f, held_rows.items, yh);
        try tr.predict(gpa, xh, n_held, pred);
        var right: usize = 0;
        for (0..n_held) |i| right += @intFromBool(std.mem.findMax(f32, pred[i * n_out ..][0..n_out]) == std.mem.findMax(f32, yh[i * n_out ..][0..n_out]));
        score.right += right;
        score.rows += n_held;
        score.fold[k] = @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(n_held));

        if (col) |c| {
            // The held part, then background rows: the first training rows in the network's
            // own (shuffled) order.
            const n_bg = @min(background, train_rows.items.len);
            const xr = try gpa.alloc(f32, (n_held + n_bg) * w);
            defer gpa.free(xr);
            @memcpy(xr[0 .. n_held * w], xh);
            for (tr.order[0..n_bg], 0..) |row, i| @memcpy(xr[(n_held + i) * w ..][0..w], x[row * w ..][0..w]);
            try c.add(.{ .tr = &tr, .t = &t, .x = xr, .y = yh, .rows = held_rows.items, .n_bg = n_bg, .fold = @intCast(k) });
        }
    }
    return score;
}

pub fn main(init: std.process.Init) !void {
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
    // After each record: where it is wrong (src/errors_records.zig), one line and errors.csv.
    var errors_on = true;
    var bad = args.len < 3;
    if (!bad) for (args[3..]) |a| {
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
            \\usage: tablecv TABLE.csv LABEL [dry] [runs=DIR|off] [fold_seed=N] [drop=COLUMN]...
            \\         [errors=off]   (after each record: where it is wrong, one line + errors.csv)
            \\         [bins=N] [fourier=N]   (either: one setup, text columns over 255 values left
            \\                                 out, numbers also in N bins, F Fourier bands)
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
            var rec = try zn.runrec.begin(gpa, io, arena, rec_flags, "zneuro-tablecv", rec_args.items, args[1], null, build_options.version, build_options.commit);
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

test "cross-validation on a small table: a rule in a text column is found, parts are scored apart" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The answer is yes exactly for colour red; `noise` says nothing; some sizes are empty.
    var text: std.Io.Writer.Allocating = .init(a);
    defer text.deinit();
    try text.writer.writeAll("id,colour,size,noise,answer\n");
    var prng: std.Random.DefaultPrng = .init(5);
    const r = prng.random();
    var first_red = false;
    for (0..200) |i| {
        const red = r.boolean();
        if (i == 0) first_red = red;
        try text.writer.print("{d},{s},", .{ i, if (red) "red" else if (r.boolean()) "blue" else "green" });
        if (r.uintLessThan(u8, 5) != 0) try text.writer.print("{d}", .{r.uintLessThan(u8, 50)});
        try text.writer.print(",{c},{s}\n", .{ @as(u8, 'a') + r.uintLessThan(u8, 6), if (red) "yes" else "no" });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "t.csv", .data = text.written() });
    const path = try std.Io.Dir.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "t.csv" });
    defer a.free(path);

    var frame = try tb.readFile(a, io, path, null);
    defer frame.deinit();
    try std.testing.expectEqual(200, frame.n_rows);
    const class = try classNumbers(a, &frame, "answer");
    defer a.free(class);
    // "no" sorts before "yes".
    try std.testing.expectEqual(@as(f32, if (first_red) 1 else 0), class[0]);
    const fold = try tb.folds(a, class, n_folds, 1);
    defer a.free(fold);
    var sizes: [n_folds]usize = @splat(0);
    for (fold) |k| sizes[k] += 1;
    for (sizes) |n| try std.testing.expectEqual(40, n);

    const s = try crossValidate(a, io, &frame, fold, .{ .label = "answer" }, .{ .steps = 400, .layers = &.{8} }, .{}, null, 0);
    try std.testing.expectEqual(200, s.rows);
    try std.testing.expect(s.share() > 0.95);
    // id, colour (3 values + other), size (value, empty flag), noise (6 + other).
    try std.testing.expectEqual(1 + 4 + 2 + 7, s.inputs);
}
