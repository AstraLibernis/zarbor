// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where a model is wrong, from its run records (plans/zarbor/archive/neurons-PLAN-2026-12-15.md "Where it is wrong", X2-X3). Each
//! record's out-of-fold predictions are joined to the data file it names; records with the
//! same fold seed (several starts) are averaged into one set; a zarbor `--repeats` record holds
//! one set per fold seed. Every column, every pair of columns and any named key is a grouping;
//! each is measured on each set (src/base/errors.zig) and ranked by its lowest z over the sets, so a
//! weak spot must hold on every fold seed to rank high.
//!
//! The chance bar: the same groupings measured on leftovers shuffled across rows (every real
//! link broken), a few times; the highest lowest-z any grouping reaches there is what chance
//! gives on this table with this many groupings. A grouping counts only above it.
//!
//! Used by `zneuro errors` (neurons/src/cli/errors.zig) and, after each record, by the
//! experiments that cross-validate (tablecv, hubgroups): `brief` prints one line and writes
//! `errors.csv` into the record. A base module (router.zig `base`); neurons re-exports it as
//! `zneuro.errors_records`.

const std = @import("std");
const table_csv = @import("csv");
const Pool = @import("zstrata").Pool;
const errs = @import("errors");
// Reading a record back lives with the writer, in the base module record.
const record = @import("record");
const field = record.field;
const text = record.text;
const resolveData = record.resolveData;
const Allocator = std.mem.Allocator;

pub const Options = struct {
    /// Group by this file's columns instead of the data file the records name (same rows).
    table_path: ?[]const u8 = null,
    /// Named keys: `COLUMN` or `COLUMN/STOP` (text cut before STOP).
    keys: []const []const u8 = &.{},
    /// Columns left out of the groupings.
    skips: []const []const u8 = &.{},
    bins: u32 = 8,
    /// Shuffles of the leftovers for the chance bar (0: none).
    nulls: u32 = 5,
    top: usize = 10,
    /// Every grouping's measures as CSV.
    out_path: ?[]const u8 = null,
    /// One line instead of the tables.
    brief: bool = false,
};

/// The best grouping of each measure and the chance bar.
pub const Summary = struct {
    bar: f64,
    together: Best,
    bunching: Best,
    pub const Best = struct { name: []const u8 = "", z: f64 = 0, size: f64 = 0, explained: f64 = 0 };
};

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
    /// The single groupings it crosses (both the same for a single one).
    a: u32 = 0,
    b: u32 = 0,
    /// A single grouping's column, whether it is a number column, and a key's text stop.
    col: usize = 0,
    numeric: bool = false,
    stop: ?u8 = null,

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
    fn explained(ms: []const errs.Measure) f64 {
        var s: f64 = 0;
        for (ms) |x| s += x.explained / @as(f64, @floatFromInt(ms.len));
        return s;
    }
    fn of(g: Grouping, which: Which) []const errs.Measure {
        return if (which == .together) g.together else g.bunching;
    }
};

/// The order of the report: groupings above the chance bar first, by how much of the error
/// their cell-mates explain (how useful); the rest by z (how sure).
const Rank = struct {
    which: Which,
    bar: f64,
    fn better(r: Rank, a: Grouping, b: Grouping) bool {
        const ma = a.of(r.which);
        const mb = b.of(r.which);
        const above_a = Grouping.minZ(ma) > r.bar;
        const above_b = Grouping.minZ(mb) > r.bar;
        if (above_a != above_b) return above_a;
        if (above_a) return Grouping.explained(ma) > Grouping.explained(mb);
        return Grouping.minZ(ma) > Grouping.minZ(mb);
    }
};

const Which = enum { together, bunching };

/// Reads the records in `dirs`, measures every grouping, prints the report (or one line with
/// `brief`), writes `opt.out_path` if given. `arena` holds everything it makes.
pub fn report(gpa: Allocator, arena: Allocator, io: std.Io, out: *std.Io.Writer, dirs: []const []const u8, opt: Options) !Summary {
    std.debug.assert(dirs.len > 0 and opt.bins >= 2);
    // The records: their data file, answer column, and predictions per fold seed.
    var data_path: ?[]const u8 = null;
    var label: ?[]const u8 = null;
    var sets: std.ArrayList(Set) = .empty;
    var truth: ?[]u8 = null;
    for (dirs) |dir| {
        var run_csv = try readTable(gpa, io, try std.Io.Dir.path.join(arena, &.{ dir, "run.csv" }));
        defer run_csv.deinit();
        const d = try resolveData(arena, io, dir, field(&run_csv, "data") orelse return error.RecordNamesNoData);
        const l = field(&run_csv, "label") orelse field(&run_csv, "arg.label") orelse return error.RecordNamesNoLabel;
        if (data_path) |p| {
            if (!std.mem.eql(u8, p, d)) return error.RecordsOnDifferentData;
        } else data_path = try arena.dupe(u8, d);
        if (label == null) label = try arena.dupe(u8, l);
        const seed0 = try std.fmt.parseInt(u64, field(&run_csv, "fold_seed") orelse "1", 10);
        const folds = try std.fmt.parseInt(u64, field(&run_csv, "folds") orelse "5", 10);

        var p = try readTable(gpa, io, try std.Io.Dir.path.join(arena, &.{ dir, "predictions.csv" }));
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
    var frame = try readTable(gpa, io, opt.table_path orelse data_path.?);
    defer frame.deinit();
    const n = frame.n_rows;
    for (sets.items) |s| {
        if (s.sum.len != n) return error.RowsDiffer;
        for (s.count) |c| if (c == 0) return error.NotEveryRowOutOfFold;
    }
    std.mem.sort(Set, sets.items, {}, struct {
        fn lt(_: void, a: Set, b: Set) bool {
            return a.seed < b.seed;
        }
    }.lt);

    // Per set: leftover (answer minus chance) and wrong beyond the model's own doubt, centred.
    const ns = sets.items.len;
    const wrong_c = try arena.alloc([]f64, ns);
    const left_c = try arena.alloc([]f64, ns);
    const wrong_var = try arena.alloc(f64, ns);
    const left_var = try arena.alloc(f64, ns);
    const wrong_raw = try arena.alloc(f64, n);
    const left_raw = try arena.alloc(f64, n);
    const accuracy = try arena.alloc(f64, ns);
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
        if (std.mem.eql(u8, name, label.?) or contains(opt.skips, name)) continue;
        const numeric = frame.kinds[c] != .categorical;
        const keys = if (!numeric) try errs.levelKeys(arena, frame.values[c]) else try errs.numberKeys(arena, frame.values[c], opt.bins);
        const i: u32 = @intCast(singles.items.len);
        try singles.append(arena, .{ .name = name, .keys = keys, .together = &.{}, .bunching = &.{}, .a = i, .b = i, .col = c, .numeric = numeric });
    }
    for (opt.keys) |spec| {
        const key = try errs.KeySpec.parse(spec);
        const col_name = key.name;
        const stop = key.stop;
        const c = frame.columnIndex(col_name) orelse return error.NoKeyColumn;
        if (frame.kinds[c] != .categorical) return error.KeyIsNotText;
        const texts = try arena.alloc(?[]const u8, n);
        for (texts, 0..) |*t, r| t.* = text(&frame, c, r);
        const i: u32 = @intCast(singles.items.len);
        try singles.append(arena, .{ .name = try arena.print("key {s}", .{spec}), .keys = try errs.textKeys(arena, texts, stop), .together = &.{}, .bunching = &.{}, .a = i, .b = i, .col = c, .stop = stop });
    }
    var all: std.ArrayList(Grouping) = .empty;
    try all.appendSlice(arena, singles.items);
    for (singles.items, 0..) |a, i| for (singles.items[i + 1 ..], i + 1..) |b, j| {
        try all.append(arena, .{ .name = try arena.print("{s} x {s}", .{ a.name, b.name }), .keys = try errs.pairKeys(arena, a.keys, b.keys), .together = &.{}, .bunching = &.{}, .a = @intCast(i), .b = @intCast(j) });
    };

    var most: usize = 1;
    for (all.items) |g| most = @max(most, g.keys.cells);
    var w = try errs.Work.init(gpa, most);
    defer w.deinit(gpa);
    for (all.items) |*g| {
        g.together = try arena.alloc(errs.Measure, ns);
        g.bunching = try arena.alloc(errs.Measure, ns);
        for (0..ns) |si| {
            g.together[si] = errs.measure(&w, g.keys, left_c[si], left_var[si]);
            g.bunching[si] = errs.measure(&w, g.keys, wrong_c[si], wrong_var[si]);
        }
    }

    // The chance bar: every grouping again on leftovers shuffled across rows.
    var bar: f64 = 0;
    if (opt.nulls > 0) {
        const order = try arena.alloc(u32, n);
        const shuf_l = try arena.alloc([]f64, ns);
        const shuf_w = try arena.alloc([]f64, ns);
        for (shuf_l, shuf_w) |*a, *b| {
            a.* = try arena.alloc(f64, n);
            b.* = try arena.alloc(f64, n);
        }
        const zl = try arena.alloc(f64, ns);
        const zw = try arena.alloc(f64, ns);
        var prng: std.Random.DefaultPrng = .init(0x5eed);
        for (0..opt.nulls) |_| {
            for (0..ns) |si| {
                for (order, 0..) |*o, i| o.* = @intCast(i);
                prng.random().shuffle(u32, order);
                for (order, 0..) |src, i| {
                    shuf_l[si][i] = left_c[si][src];
                    shuf_w[si][i] = wrong_c[si][src];
                }
            }
            for (all.items) |g| {
                for (0..ns) |si| {
                    zl[si] = errs.measure(&w, g.keys, shuf_l[si], left_var[si]).z();
                    zw[si] = errs.measure(&w, g.keys, shuf_w[si], wrong_var[si]).z();
                }
                bar = @max(bar, @max(minOf(zl), minOf(zw)));
            }
        }
    }

    const best_t = bestOf(all.items, .{ .which = .together, .bar = bar });
    const best_b = bestOf(all.items, .{ .which = .bunching, .bar = bar });
    const summary: Summary = .{
        .bar = bar,
        .together = .{ .name = best_t.name, .z = Grouping.minZ(best_t.together), .size = Grouping.mean(best_t.together), .explained = Grouping.explained(best_t.together) },
        .bunching = .{ .name = best_b.name, .z = Grouping.minZ(best_b.bunching), .size = Grouping.mean(best_b.bunching), .explained = Grouping.explained(best_b.bunching) },
    };

    if (opt.brief) {
        try out.writeAll("where it is wrong: ");
        if (summary.together.z > bar) {
            try out.print("same way by {s} (explains {d:.1}%, z {d:.1})", .{ summary.together.name, 100 * summary.together.explained, summary.together.z });
        } else try out.writeAll("same way: nothing above chance");
        if (summary.bunching.z > bar) {
            try out.print("; confident and wrong by {s} (explains {d:.1}%, z {d:.1})", .{ summary.bunching.name, 100 * summary.bunching.explained, summary.bunching.z });
        } else try out.writeAll("; confident and wrong: nothing above chance");
        try out.print("; chance reaches z {d:.1}\n", .{bar});
    } else {
        try out.print("# Where it is wrong: {s}, answer {s}\n\n{d} rows; {d} record{s}; {d} fold seed{s} (", .{
            opt.table_path orelse data_path.?, label.?, n, dirs.len, if (dirs.len == 1) "" else "s", ns, if (ns == 1) "" else "s",
        });
        for (sets.items, 0..) |s, si| try out.print("{s}{d}: {d:.2}% right", .{ if (si == 0) "" else ", ", s.seed, 100 * accuracy[si] });
        try out.print("); {d} groupings ({d} single, {d} pairs); numbers in {d} bins.\n", .{ all.items.len, singles.items.len, all.items.len - singles.items.len, opt.bins });
        if (opt.nulls > 0)
            try out.print("\nChance bar: with the leftovers shuffled across rows ({d} times), the best grouping reaches z {d:.1}. Above it: real.\n", .{ opt.nulls, bar })
        else
            try out.writeAll("\nNo chance bar (nulls=0).\n");
        try table(out, arena, all.items, opt.top, .together, "Wrong the same way inside a cell (what a hub can read)", bar, opt.nulls > 0);
        try table(out, arena, all.items, opt.top, .bunching, "More wrong than it expected, bunched in some cells (confident and wrong)", bar, opt.nulls > 0);
        try out.writeAll("\nz: the analysis-of-variance F test as a normal score (how many standard deviations above what random cells of these sizes give), lowest over the fold seeds. Size: how alike two rows of one cell are, as a share of the spread over all rows (0: no more alike than any two rows). Explains: the share of the error a row's cell-mates could account for (how useful; z says how sure). Above the chance bar, rows are ranked by it.\n");
    }

    if (opt.out_path) |path| {
        var buf: std.Io.Writer.Allocating = .init(arena);
        try buf.writer.print("grouping,cells,pairs,measure,fold_seed,value,f,df1,df2,z,explained,chance_bar\n", .{});
        for (all.items) |g| for ([_][]const errs.Measure{ g.together, g.bunching }, [_][]const u8{ "together", "bunching" }) |ms, mn| {
            for (ms, sets.items) |m, s| try buf.writer.print("\"{s}\",{d},{d},{s},{d},{d},{d},{d},{d},{d},{d},{d}\n", .{ g.name, g.keys.cells, m.pairs, mn, s.seed, m.value, m.f, m.df1, m.df2, m.z(), m.explained, bar });
        };
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.written() });
        if (!opt.brief) try out.print("wrote {s}\n", .{path});
    }
    return summary;
}

/// A table read as neurons' `table.readFile` reads one without an encoding: one thread, every
/// column's kind sniffed, up to 4 GiB.
fn readTable(gpa: Allocator, io: std.Io, path: []const u8) !table_csv.Frame {
    const pool = try Pool.init(gpa, 1);
    defer pool.deinit();
    return table_csv.readCsv(gpa, io, pool, path, 4 << 30);
}

/// After a cross-validated run's record is written: one line on where it is wrong, and every
/// grouping's measures in `errors.csv` beside the record's other files. A failure is reported
/// on that line, not passed on: the run itself has succeeded.
pub fn afterRecord(gpa: Allocator, io: std.Io, out: *std.Io.Writer, record_path: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const csv = try std.Io.Dir.path.join(arena, &.{ record_path, "errors.csv" });
    _ = report(gpa, arena, io, out, &.{record_path}, .{ .brief = true, .out_path = csv }) catch |e| {
        try out.print("where it is wrong: not measured ({t})\n", .{e});
    };
}

fn minOf(xs: []const f64) f64 {
    var m: f64 = std.math.inf(f64);
    for (xs) |x| m = @min(m, x);
    return m;
}

fn bestOf(all: []const Grouping, rank: Rank) Grouping {
    var best = all[0];
    for (all[1..]) |g| if (rank.better(g, best)) {
        best = g;
    };
    return best;
}

fn table(out: *std.Io.Writer, arena: Allocator, all: []Grouping, top: usize, which: Which, title: []const u8, bar: f64, has_bar: bool) !void {
    const order = try arena.dupe(Grouping, all);
    std.mem.sort(Grouping, order, Rank{ .which = which, .bar = bar }, Rank.better);
    try out.print("\n## {s}\n\n| grouping | cells | pairs | size | explains | z per fold seed |{s}\n| --- | ---: | ---: | ---: | ---: | --- |{s}\n", .{ title, if (has_bar) " above chance |" else "", if (has_bar) " --- |" else "" });
    for (order[0..@min(top, order.len)]) |g| {
        const ms = g.of(which);
        try out.print("| {s} | {d} | {d} | {d:.3} | {d:.1}% | ", .{ g.name, g.keys.cells, ms[0].pairs, Grouping.mean(ms), 100 * Grouping.explained(ms) });
        for (ms, 0..) |m, i| try out.print("{s}{d:.1}", .{ if (i == 0) "" else ", ", m.z() });
        try out.writeAll(" |");
        if (has_bar) try out.writeAll(if (Grouping.minZ(ms) > bar) " **yes** |" else " no |");
        try out.writeAll("\n");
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

fn contains(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}
