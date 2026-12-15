// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Seeded tables for training and timing: made again on any machine instead of copied.
//!
//! Synthetic columns (always): 10 numeric (uniform, normal, skewed, a few missing), 3 text
//! columns of 5, 40 and 200 values (under the trees' 255-level default), and a two-class answer
//! from a non-linear rule of six of them plus noise.
//!
//! Pure mode (no `--from=`): `id`, the synthetic columns, `y` (that rule's answer). 500k rows, seed
//! 42: sha256 7cff520a650dd58b6f15fe896482a9132586acaa49f8a2e6be2ff030bc5ccae2 (decision D3's
//! bench table, docs/measurements.md).
//!
//! Real-based mode (`--from=TABLE --label=COLUMN`): a hint of real data. Each new row starts from a
//! real row chosen at random and takes its answer. Every other real column keeps that row's value,
//! or with chance `swap` takes the value of another real row with the same answer; a number that
//! is not zero gets a nudge of a few percent (zeros stay zero, so spikes such as "spent nothing"
//! survive); missing stays missing. Then the synthetic columns, and the answer: the real row's, or
//! with chance `mix` the synthetic rule's (two-valued answers only; the rule's 0 and 1 are the
//! answer's first and second value in file order). So real and synthetic columns both carry
//! signal. Columns: `id`, the real ones (without `--drop=` ones and the answer), the synthetic ones,
//! the answer under its own name. Rows of the source whose answer is missing are not used.
//! Counts go to stderr: rows identical to their source row in the real columns, answers mixed.
//! Spaceship Titanic (the family fixture's v0-raw train.csv, sha256 cdfafc88...efff), `--label=Transported
//! --drop=PassengerId --drop=Name`, 500k rows, seed 42: sha256
//! 38e435510f1959a28cc31843dee90542434a73594ed5beb8fd6489b877a0163e; 37 rows identical to their
//! source, 124,748 answers changed. Why mix 0.5: at 0.25 the synthetic columns added nothing to
//! the real ones (docs/measurements.md, D3).
//!
//! Run: zig build bench-gentable -Doptimize=ReleaseFast -- [--rows=N] [--seed=N]
//!        [--from=TABLE --label=COLUMN [--drop=COLUMN]... [--swap=0.3] [--mix=0.5]] > table.csv

const std = @import("std");
const version = @import("version");
const cli_args = @import("args");
const Pool = @import("zstrata").Pool;
const csv = @import("csv");

const Options = struct {
    rows: usize = 500_000,
    seed: u64 = 42,
    from: ?[]const u8 = null,
    label: ?[]const u8 = null,
    drop: std.ArrayList([]const u8) = .empty,
    swap: f64 = 0.3,
    mix: f64 = 0.5,
};

pub fn main(init: std.process.Init) !void {
    version.answer(init, "bench-gentable");
    const gpa = init.arena.allocator();
    const args = try init.minimal.args.toSlice(gpa);
    var o: Options = .{};
    for (args[1..]) |a| {
        const k, const v = switch (cli_args.parse(a)) {
            .flag => |f| .{ f.key, f.val },
            .bare, .positional => return usage(a),
        };
        if (std.mem.eql(u8, k, "rows")) {
            o.rows = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "seed")) {
            o.seed = try std.fmt.parseInt(u64, v, 10);
        } else if (std.mem.eql(u8, k, "from")) {
            o.from = v;
        } else if (std.mem.eql(u8, k, "label")) {
            o.label = v;
        } else if (std.mem.eql(u8, k, "drop")) {
            try o.drop.append(gpa, v);
        } else if (std.mem.eql(u8, k, "swap")) {
            o.swap = try std.fmt.parseFloat(f64, v);
        } else if (std.mem.eql(u8, k, "mix")) {
            o.mix = try std.fmt.parseFloat(f64, v);
        } else return usage(a);
    }
    if ((o.from == null) != (o.label == null)) return usage("--from= and --label= go together");

    var buf: [1 << 16]u8 = undefined;
    var fw = std.Io.File.stdout().writerStreaming(init.io, &buf);
    const w = &fw.interface;
    var prng = std.Random.DefaultPrng.init(o.seed);
    const r = prng.random();

    if (o.from) |path| {
        try realBased(gpa, init.io, w, r, o, path);
    } else {
        try w.writeAll("id," ++ synth_header ++ ",y\n");
        for (0..o.rows) |i| {
            try w.print("{d}", .{i});
            const y = try synthetic(r, w);
            try w.print(",{d}\n", .{y});
        }
    }
    try w.flush();
}

fn usage(what: []const u8) error{BadArgs} {
    std.debug.print("gentable: cannot use '{s}'\nusage: gentable [--rows=N] [--seed=N] [--from=TABLE --label=COLUMN [--drop=COLUMN]... [--swap=F] [--mix=F]]\n", .{what});
    return error.BadArgs;
}

const synth_header = "u0,u1,u2,n0,n1,n2,s0,s1,m0,m1,c5,c40,c200";

/// Writes the synthetic columns, each after a comma; returns the rule's answer. The order of
/// draws is fixed: pure mode's bytes depend on it.
fn synthetic(r: std.Random, w: *std.Io.Writer) !u8 {
    var x: [10]f64 = undefined;
    for (x[0..3]) |*v| v.* = r.float(f64);
    for (x[3..6]) |*v| v.* = r.floatNorm(f64);
    for (x[6..8]) |*v| v.* = r.floatExp(f64);
    for (x[8..10]) |*v| v.* = r.float(f64) * 100;
    const c5 = r.uintLessThan(u32, 5);
    const c40 = r.uintLessThan(u32, 40);
    // Few values carry most rows, as text columns do.
    const c200: u32 = @trunc(@min(199, 200 * std.math.pow(f64, r.float(f64), 3)));

    const z = 2.0 * (x[0] - 0.5) * (x[3] + 0.3) + @sin(4 * x[1]) + 0.8 * std.math.log1p(x[6]) -
        0.03 * (x[8] - 50) * (if (c5 == 2) @as(f64, 1) else -0.5) +
        (if (c40 % 7 == 0) @as(f64, 0.9) else 0) - 0.006 * @as(f64, @floatFromInt(c200)) +
        1.2 * r.floatNorm(f64);

    for (x, 0..) |v, k| {
        // About 3% missing in m0 and m1.
        if (k >= 8 and r.float(f64) < 0.03) {
            try w.writeAll(",");
        } else {
            try w.print(",{d:.4}", .{v});
        }
    }
    try w.print(",k{d},g{d},t{d}", .{ c5, c40, c200 });
    return if (z > 0) 1 else 0;
}

/// Most answer values a source may have (each gets its own list of rows).
const max_classes = 16;

fn realBased(gpa: std.mem.Allocator, io: std.Io, w: *std.Io.Writer, r: std.Random, o: Options, path: []const u8) !void {
    const pool = try Pool.init(gpa, 0);
    defer pool.deinit();
    var f = try csv.readCsv(gpa, io, pool, path, 1 << 31);
    defer f.deinit();
    var shape: std.Io.Writer.Allocating = .init(gpa);
    csv.checkShape(&f, &shape.writer) catch |e| {
        std.debug.print("{s}", .{shape.written()});
        return e;
    };
    const label = f.columnIndex(o.label.?) orelse return usage(o.label.?);

    // The real columns kept, in file order.
    var keep: std.ArrayList(usize) = .empty;
    for (f.names, 0..) |name, c| {
        if (c == label) continue;
        const dropped = for (o.drop.items) |d| {
            if (std.mem.eql(u8, d, name)) break true;
        } else false;
        if (!dropped) try keep.append(gpa, c);
    }
    for (o.drop.items) |d| if (f.columnIndex(d) == null) return usage(d);

    // Rows by answer: value -> its rows. Missing answers are left out.
    var answers: std.ArrayList(f32) = .empty;
    var by_answer: [max_classes]std.ArrayList(u32) = @splat(.empty);
    var class_of = try gpa.alloc(u8, f.n_rows);
    var sources: std.ArrayList(u32) = .empty;
    for (f.values[label], 0..) |v, i| {
        if (std.math.isNan(v)) continue;
        const k = for (answers.items, 0..) |a, j| {
            if (a == v) break j;
        } else blk: {
            if (answers.items.len == max_classes) {
                std.debug.print("gentable: {s} has more than {d} values\n", .{ o.label.?, max_classes });
                return error.TooManyAnswers;
            }
            try answers.append(gpa, v);
            break :blk answers.items.len - 1;
        };
        class_of[i] = @intCast(k);
        try by_answer[k].append(gpa, @intCast(i));
        try sources.append(gpa, @intCast(i));
    }
    if (sources.items.len == 0) return error.NoRows;
    const two = answers.items.len == 2;

    try w.writeAll("id");
    for (keep.items) |c| try w.print(",{s}", .{f.names[c]});
    try w.print("," ++ synth_header ++ ",{s}\n", .{f.names[label]});

    var copies: usize = 0;
    var mixed: usize = 0;
    for (0..o.rows) |i| {
        const src = sources.items[r.uintLessThan(usize, sources.items.len)];
        const group = by_answer[class_of[src]].items;
        try w.print("{d}", .{i});
        var same = true;
        for (keep.items) |c| {
            const from = if (r.float(f64) < o.swap) group[r.uintLessThan(usize, group.len)] else src;
            var v = f.values[c][from];
            if (f.kinds[c] == .numeric and !std.math.isNan(v) and v != 0) {
                const nudged: f64 = @as(f64, v) * (1 + 0.05 * r.floatNorm(f64));
                // Two decimals; a nudge never flips the sign or makes a zero.
                const rounded = @round(nudged * 100) / 100;
                v = @floatCast(if (rounded == 0 or (rounded > 0) != (v > 0)) @as(f64, v) else rounded);
            }
            const orig = f.values[c][src];
            if (!(v == orig or (std.math.isNan(v) and std.math.isNan(orig)))) same = false;
            try w.writeAll(",");
            try field(w, &f, c, v);
        }
        if (same) copies += 1;
        const y = try synthetic(r, w);
        var answer = f.values[label][src];
        if (two and r.float(f64) < o.mix) {
            const pick = answers.items[y];
            if (pick != answer) mixed += 1;
            answer = pick;
        }
        try w.writeAll(",");
        try field(w, &f, label, answer);
        try w.writeAll("\n");
    }
    std.debug.print("gentable: {d} rows from {d} real ones; {d} identical to their source row in the real columns; {d} answers changed by the synthetic rule\n", .{ o.rows, sources.items.len, copies, mixed });
}

/// One field: a number, a category's text (quoted when it holds a comma, quote or line end),
/// or nothing for missing.
fn field(w: *std.Io.Writer, f: *const csv.Frame, c: usize, v: f32) !void {
    if (std.math.isNan(v)) return;
    if (f.kinds[c] == .numeric) return w.print("{d}", .{v});
    const text = f.levels[c][@trunc(v)];
    if (std.mem.findAny(u8, text, ",\"\r\n") == null) return w.writeAll(text);
    try w.writeAll("\"");
    for (text) |ch| {
        if (ch == '"') try w.writeAll("\"");
        try w.writeByte(ch);
    }
    try w.writeAll("\"");
}
