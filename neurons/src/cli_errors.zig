// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro errors RECORD...`: where a model is wrong, from its run records (docs/PLAN.md "Where
//! it is wrong", X2). Each record's out-of-fold predictions are joined to the data file it
//! names; records with the same fold seed (several starts) are averaged into one set; a
//! zarbor `--repeats` record holds one set per fold seed. Every column, every pair of columns
//! and any named key is a grouping; each is measured on each set (src/errors.zig) and ranked
//! by its lowest z over the sets, so a weak spot must hold on every fold seed to rank high.

const std = @import("std");
const zneuro = @import("zneuro");
const tb = zneuro.table;
const errs = zneuro.errors;
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: zneuro errors RECORD_DIR... [table=FILE] [key=COLUMN[/STOP]]... [skip=COLUMN]...
    \\                     [bins=8] [draws=20] [top=10] [out=FILE.csv]
    \\  Where a model is wrong: its out-of-fold mistakes grouped by every column, every pair of
    \\  columns (numbers in BINS equal-count bins) and each named key (rows with the same text,
    \\  cut before STOP: key=Name/, is a surname). Two measures, each against DRAWS random
    \\  groupings of the same sizes (z = control spreads above them):
    \\    together  inside a cell, the model is wrong the same way (what a hub can read)
    \\    bunching  more wrong answers than the model expected gather in some cells (an error
    \\              heatmap, less the model's own doubt: wrong minus min(chance, 1 - chance))
    \\  Records with the same fold seed are averaged (several starts); different fold seeds are
    \\  measured apart and a grouping ranks by its lowest z. table=FILE: group by this file's
    \\  columns instead of the data file the records name (same rows, same order).
    \\
;

/// One set of out-of-fold predictions: a fold seed's, averaged over the records that share it.
const Set = struct {
    seed: u64,
    sum: []f64,
    count: []u32,
};

const Grouping = struct {
    name: []const u8,
    keys: errs.Keys,
    together: []errs.Measure,
    bunching: []errs.Measure,

    fn minZ(ms: []const errs.Measure) f64 {
        var m: f64 = std.math.inf(f64);
        for (ms) |x| m = @min(m, x.z());
        return m;
    }
    fn mean(ms: []const errs.Measure) f64 {
        var s: f64 = 0;
        for (ms) |x| s += x.value / @as(f64, @floatFromInt(ms.len));
        return s;
    }
    fn pairs(g: Grouping) u64 {
        return g.together[0].pairs;
    }
};

pub fn run(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    var dirs: std.ArrayList([]const u8) = .empty;
    var key_specs: std.ArrayList([]const u8) = .empty;
    var skips: std.ArrayList([]const u8) = .empty;
    var table_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var bins: u32 = 8;
    var draws: u32 = 20;
    var top: usize = 10;
    for (args) |a| {
        if (std.mem.startsWith(u8, a, "table=")) {
            table_path = a["table=".len..];
        } else if (std.mem.startsWith(u8, a, "key=")) {
            try key_specs.append(arena, a["key=".len..]);
        } else if (std.mem.startsWith(u8, a, "skip=")) {
            try skips.append(arena, a["skip=".len..]);
        } else if (std.mem.startsWith(u8, a, "out=")) {
            out_path = a["out=".len..];
        } else if (std.mem.startsWith(u8, a, "bins=")) {
            bins = try std.fmt.parseInt(u32, a["bins=".len..], 10);
        } else if (std.mem.startsWith(u8, a, "draws=")) {
            draws = try std.fmt.parseInt(u32, a["draws=".len..], 10);
        } else if (std.mem.startsWith(u8, a, "top=")) {
            top = try std.fmt.parseInt(usize, a["top=".len..], 10);
        } else if (std.mem.findScalar(u8, a, '=') != null) {
            try out.writeAll(usage);
            return error.Usage;
        } else try dirs.append(arena, a);
    }
    if (dirs.items.len == 0 or bins < 2 or draws < 2) {
        try out.writeAll(usage);
        return error.Usage;
    }

    // The records: their data file, answer column, and predictions per fold seed.
    var data_path: ?[]const u8 = null;
    var label: ?[]const u8 = null;
    var sets: std.ArrayList(Set) = .empty;
    var truth: ?[]u8 = null;
    for (dirs.items) |dir| {
        var run_csv = try tb.readFile(gpa, io, try std.Io.Dir.path.join(arena, &.{ dir, "run.csv" }), null);
        defer run_csv.deinit();
        const d = try resolveData(arena, io, dir, field(&run_csv, "data") orelse return error.RecordNamesNoData);
        const l = field(&run_csv, "label") orelse field(&run_csv, "arg.label") orelse return error.RecordNamesNoLabel;
        if (data_path) |p| {
            if (!std.mem.eql(u8, p, d)) return error.RecordsOnDifferentData;
        } else data_path = try arena.dupe(u8, d);
        if (label == null) label = try arena.dupe(u8, l);
        const seed0 = try std.fmt.parseInt(u64, field(&run_csv, "fold_seed") orelse "1", 10);
        const folds = try std.fmt.parseInt(u64, field(&run_csv, "folds") orelse "5", 10);

        var p = try tb.readFile(gpa, io, try std.Io.Dir.path.join(arena, &.{ dir, "predictions.csv" }), null);
        defer p.deinit();
        const c_row = p.columnIndex("row") orelse return error.BadPredictions;
        const c_fold = p.columnIndex("fold") orelse return error.BadPredictions;
        const c_label = p.columnIndex("label") orelse return error.BadPredictions;
        const c_pred = p.columnIndex("pred") orelse return error.BadPredictions;
        const c_sample = p.columnIndex("sample");
        var n: usize = 0;
        for (p.values[c_row]) |r| n = @max(n, @as(usize, @trunc(r)) + 1);
        for (0..p.n_rows) |i| {
            if (c_sample) |cs| if (!std.mem.eql(u8, text(&p, cs, i) orelse "", "out")) continue;
            const row: usize = @trunc(p.values[c_row][i]);
            const y = p.values[c_label][i];
            if (y != 0 and y != 1) return error.OnlyTwoClassAnswers;
            const seed = seed0 + @as(u64, @trunc(p.values[c_fold][i])) / folds;
            const set = try setFor(arena, &sets, seed, n);
            if (truth == null) {
                truth = try arena.alloc(u8, n);
                @memset(truth.?, 2);
            } else if (truth.?.len != n) return error.RecordsOnDifferentRows;
            set.sum[row] += p.values[c_pred][i];
            set.count[row] += 1;
            truth.?[row] = @trunc(y);
        }
    }

    // The table the rows are grouped by.
    var frame = try tb.readFile(gpa, io, table_path orelse data_path.?, null);
    defer frame.deinit();
    const n = frame.n_rows;
    for (sets.items) |s| {
        if (s.sum.len < n) return error.RowsDiffer;
        for (s.count[0..n]) |c| if (c == 0) return error.NotEveryRowOutOfFold;
    }
    std.mem.sort(Set, sets.items, {}, struct {
        fn lt(_: void, a: Set, b: Set) bool {
            return a.seed < b.seed;
        }
    }.lt);

    // Per set: wrong (centred) and leftover (centred).
    const ns = sets.items.len;
    const wrong_c = try arena.alloc([]f64, ns);
    const left_c = try arena.alloc([]f64, ns);
    const wrong_var = try arena.alloc(f64, ns);
    const left_var = try arena.alloc(f64, ns);
    const wrong_raw = try arena.alloc(f64, n);
    const left_raw = try arena.alloc(f64, n);
    var accuracy = try arena.alloc(f64, ns);
    for (sets.items, 0..) |s, si| {
        var right: usize = 0;
        for (0..n) |r| {
            const chance = s.sum[r] / @as(f64, @floatFromInt(s.count[r]));
            const y: f64 = @floatFromInt(truth.?[r]);
            left_raw[r] = y - chance;
            const ok = (chance >= 0.5) == (truth.?[r] == 1);
            // Wrong beyond what the model expected: at 55% it expects to be wrong 45% of the
            // time. Raw wrongness bunches wherever the answer is hard (coin flips), which
            // every model shows; the surprise bunches only where it is confident and wrong.
            wrong_raw[r] = (if (ok) @as(f64, 0) else 1) - @min(chance, 1 - chance);
            right += @intFromBool(ok);
        }
        accuracy[si] = @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(n));
        const wc = try errs.centred(arena, wrong_raw);
        const lc = try errs.centred(arena, left_raw);
        wrong_c[si] = wc.values;
        wrong_var[si] = wc.variance;
        left_c[si] = lc.values;
        left_var[si] = lc.variance;
    }

    // Groupings: each column but the answer and the skipped, each named key, every pair.
    var singles: std.ArrayList(Grouping) = .empty;
    for (frame.names, 0..) |name, c| {
        if (std.mem.eql(u8, name, label.?)) continue;
        if (contains(skips.items, name)) continue;
        const keys = if (frame.kinds[c] == .categorical) try errs.levelKeys(arena, frame.values[c]) else try errs.numberKeys(arena, frame.values[c], bins);
        try singles.append(arena, .{ .name = name, .keys = keys, .together = &.{}, .bunching = &.{} });
    }
    for (key_specs.items) |spec| {
        const slash = std.mem.findScalar(u8, spec, '/');
        const col_name = spec[0 .. slash orelse spec.len];
        const stop: ?u8 = if (slash) |s| (if (spec.len == s + 2) spec[s + 1] else return error.BadKey) else null;
        const c = frame.columnIndex(col_name) orelse return error.NoKeyColumn;
        if (frame.kinds[c] != .categorical) return error.KeyIsNotText;
        const texts = try arena.alloc(?[]const u8, n);
        for (texts, 0..) |*t, r| t.* = text(&frame, c, r);
        try singles.append(arena, .{ .name = try arena.print("key {s}", .{spec}), .keys = try errs.textKeys(arena, texts, stop), .together = &.{}, .bunching = &.{} });
    }
    var all: std.ArrayList(Grouping) = .empty;
    try all.appendSlice(arena, singles.items);
    for (singles.items, 0..) |a, i| for (singles.items[i + 1 ..]) |b| {
        try all.append(arena, .{ .name = try arena.print("{s} x {s}", .{ a.name, b.name }), .keys = try errs.pairKeys(arena, a.keys, b.keys), .together = &.{}, .bunching = &.{} });
    };

    var most: usize = 1;
    for (all.items) |g| most = @max(most, g.keys.cells);
    var w = try errs.Work.init(gpa, n, most);
    defer w.deinit(gpa);
    for (all.items, 0..) |*g, gi| {
        g.together = try arena.alloc(errs.Measure, ns);
        g.bunching = try arena.alloc(errs.Measure, ns);
        for (0..ns) |si| {
            const seed = 1 + gi * 64 + si;
            g.together[si] = errs.measure(&w, g.keys, left_c[si], left_var[si], draws, seed);
            g.bunching[si] = errs.measure(&w, g.keys, wrong_c[si], wrong_var[si], draws, seed);
        }
    }

    try out.print("# Where it is wrong: {s}, answer {s}\n\n{d} rows; {d} record{s}; {d} fold seed{s} (", .{
        table_path orelse data_path.?, label.?, n, dirs.items.len, if (dirs.items.len == 1) "" else "s", ns, if (ns == 1) "" else "s",
    });
    for (sets.items, 0..) |s, si| try out.print("{s}{d}: {d:.2}% right", .{ if (si == 0) "" else ", ", s.seed, 100 * accuracy[si] });
    try out.print("); {d} groupings ({d} single, {d} pairs); numbers in {d} bins; {d} random groupings each.\n", .{ all.items.len, singles.items.len, all.items.len - singles.items.len, bins, draws });
    try table(out, arena, all.items, top, .together, "Wrong the same way inside a cell (what a hub can read)");
    try table(out, arena, all.items, top, .bunching, "More wrong than it expected, bunched in some cells (confident and wrong)");
    try out.writeAll("\nz: how many spreads of the random groupings above their mean, lowest over the fold seeds. Size: the correlation between two rows of one cell (0: no more alike than any two rows).\n");

    if (out_path) |path| {
        var buf: std.Io.Writer.Allocating = .init(arena);
        try buf.writer.writeAll("grouping,cells,pairs,measure,fold_seed,value,control_mean,control_sd,z\n");
        for (all.items) |g| for ([_][]const errs.Measure{ g.together, g.bunching }, [_][]const u8{ "together", "bunching" }) |ms, mn| {
            for (ms, sets.items) |m, s| try buf.writer.print("\"{s}\",{d},{d},{s},{d},{d},{d},{d},{d}\n", .{ g.name, g.keys.cells, m.pairs, mn, s.seed, m.value, m.control_mean, m.control_sd, m.z() });
        };
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.written() });
        try out.print("wrote {s}\n", .{path});
    }
}

const Which = enum { together, bunching };

fn table(out: *std.Io.Writer, arena: Allocator, all: []Grouping, top: usize, which: Which, title: []const u8) !void {
    const order = try arena.dupe(Grouping, all);
    std.mem.sort(Grouping, order, which, struct {
        fn gt(wh: Which, a: Grouping, b: Grouping) bool {
            const ma = if (wh == .together) a.together else a.bunching;
            const mb = if (wh == .together) b.together else b.bunching;
            return Grouping.minZ(ma) > Grouping.minZ(mb);
        }
    }.gt);
    try out.print("\n## {s}\n\n| grouping | cells | pairs | size | z per fold seed |\n| --- | ---: | ---: | ---: | --- |\n", .{title});
    for (order[0..@min(top, order.len)]) |g| {
        const ms = if (which == .together) g.together else g.bunching;
        try out.print("| {s} | {d} | {d} | {d:.3} | ", .{ g.name, g.keys.cells, g.pairs(), Grouping.mean(ms) });
        for (ms, 0..) |m, i| try out.print("{s}{d:.1}", .{ if (i == 0) "" else ", ", m.z() });
        try out.writeAll(" |\n");
    }
}

/// The set of fold seed `seed`, made (for `n` rows) the first time it is seen.
fn setFor(arena: Allocator, sets: *std.ArrayList(Set), seed: u64, n: usize) !*Set {
    for (sets.items) |*s| if (s.seed == seed) {
        if (s.sum.len != n) return error.RecordsOnDifferentRows;
        return s;
    };
    const sum = try arena.alloc(f64, n);
    @memset(sum, 0);
    const count = try arena.alloc(u32, n);
    @memset(count, 0);
    try sets.append(arena, .{ .seed = seed, .sum = sum, .count = count });
    return &sets.items[sets.items.len - 1];
}

/// The value of `key` in a record's run.csv (columns run_id, key, value).
fn field(f: *const tb.Frame, key: []const u8) ?[]const u8 {
    const ck = f.columnIndex("key") orelse return null;
    const cv = f.columnIndex("value") orelse return null;
    for (0..f.n_rows) |r| {
        const k = text(f, ck, r) orelse continue;
        if (std.mem.eql(u8, k, key)) return text(f, cv, r);
    }
    return null;
}

/// A categorical field's text, or null (missing, or a number column).
fn text(f: *const tb.Frame, c: usize, r: usize) ?[]const u8 {
    if (f.kinds[c] != .categorical) return null;
    const v = f.values[c][r];
    if (std.math.isNan(v)) return null;
    return f.levels[c][@as(usize, @trunc(v))];
}

fn contains(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}

/// A record's data path as written: absolute, or relative to where the run was started, which
/// is not recorded; tried here as given, then beside the record's runs folder.
fn resolveData(arena: Allocator, io: std.Io, dir: []const u8, path: []const u8) ![]const u8 {
    if (std.Io.Dir.path.isAbsolute(path) or exists(io, path)) return path;
    const runs = std.Io.Dir.path.dirname(std.mem.trimEnd(u8, dir, "/")) orelse ".";
    const base = std.Io.Dir.path.dirname(runs) orelse ".";
    const beside = try std.Io.Dir.path.join(arena, &.{ base, path });
    if (!exists(io, beside)) return error.DataFileNotFound;
    return beside;
}

fn exists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}
