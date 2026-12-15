// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Run records for a network on a raw table: zarbor's format (`zarbor.record`, zarbor's
//! docs/runs.md), measured with zarbor's model-agnostic `inspect`, so a network's record and
//! a tree ensemble's read as one table. Everything is per **table column**: a column's
//! encoded inputs (`Sex=female`, `Sex other`, `Age empty`) are shuffled, swapped and summed as
//! one, so "Sex" means the same thing in both tools' records.
//!
//! What a network adds to the trees' files: `weights.csv` (the first layer, each weight named
//! by its input and column) and `w1_abs` in `features.csv`. Its SHAP values are sampling
//! estimates against a background of training rows (interventional); the trees' are exact.
//!
//! The recorded outputs follow zarbor's: a number is one output; two classes are one output,
//! the class that sorts last (zarbor's class 1), as a probability (`pred`) and log-odds
//! (`raw`); more classes are one output each in sorted order, `raw` their log-probability.

const std = @import("std");
const zarbor = @import("zarbor");
/// zarbor's record module: the format, the writer, `headers` (for records written by hand).
pub const record = zarbor.record;
/// zarbor's model-agnostic permutation importance and sampling SHAP.
pub const inspect = zarbor.inspect;
const table = @import("table.zig");
const recipe = @import("../engine/recipe.zig");
const Allocator = std.mem.Allocator;

pub const Flags = record.Flags;
pub const Ids = record.Ids;
pub const Run = record.Run;

/// The record flags, as zneuro writes flags.
pub const usage =
    \\run record (zarbor's docs/runs.md): every table run writes runs/<id>/ and a line in runs/index.csv
    \\  --runs DIR               where records go (default: runs/ beside --out)
    \\  --no-record              write no record
    \\  --record-shap out|off    SHAP values of the held-back rows (default out)
    \\  --record-shap-rows N     at most N rows of SHAP values (default 5000, 0 = all)
    \\  --record-shap-samples N  column orders per row, each both ways (default 32)
    \\  --record-background N    training rows the absent columns are drawn from (default 100)
    \\  --record-perm N          permutation importance: N shuffles per column (default 5, 0 = off)
    \\  --record-weights first|all|off   first-layer weights: the first network's, all, none
    \\  --id-col COLUMN          carry this column into the record's per-row files
    \\
;

/// Start a record, or null under `--no-record`.
pub fn begin(gpa: Allocator, io: std.Io, arena: Allocator, f: Flags, tool: []const u8, args: []const []const u8, data_path: []const u8, save_path: ?[]const u8, version: []const u8, commit: []const u8) !?record.Run {
    if (f.off) return null;
    return try record.Run.begin(gpa, io, .{
        .root = try f.root(arena, save_path),
        .tool = tool,
        .args = args,
        .data_path = data_path,
        .version = version,
        .commit = commit,
    });
}

/// How a table's network outputs become recorded outputs (see the file's header).
pub const Outputs = struct {
    /// Network outputs.
    net: usize,
    /// Recorded outputs.
    k: usize,
    classes: bool,
    /// Each class's place in sorted order (zarbor's class number).
    rank: []u32,
    /// Two classes: the network outputs of zarbor's class 1 and class 0.
    hi: usize = 0,
    lo: usize = 0,

    pub fn init(gpa: Allocator, t: *const table.Table) !Outputs {
        const n = t.outputs();
        const rank = try gpa.alloc(u32, t.classes.len);
        for (t.classes, rank) |c, *r| {
            var below: u32 = 0;
            for (t.classes) |other| below += @intFromBool(std.mem.lessThan(u8, other, c));
            r.* = below;
        }
        var o: Outputs = .{ .net = n, .k = if (t.classes.len == 0 or n == 2) 1 else n, .classes = t.classes.len != 0, .rank = rank };
        if (n == 2 and o.classes) {
            o.hi = if (rank[0] == 1) 0 else 1;
            o.lo = 1 - o.hi;
        }
        return o;
    }

    pub fn deinit(o: *Outputs, gpa: Allocator) void {
        gpa.free(o.rank);
    }

    /// One row's network outputs (probabilities, or a value) as recorded `pred` and `raw`.
    pub fn convert(o: Outputs, net: []const f32, pred: []f64, raw: []f64) void {
        if (!o.classes) {
            pred[0] = net[0];
            raw[0] = net[0];
        } else if (o.net == 2) {
            pred[0] = net[o.hi];
            raw[0] = @log(clampP(net[o.hi]) / clampP(net[o.lo]));
        } else for (net, o.rank) |p, r| {
            pred[r] = p;
            raw[r] = @log(clampP(p));
        }
    }

    /// The recorded label of one row's targets: the class number, or the value.
    pub fn label(o: Outputs, y: []const f32) f64 {
        return if (o.classes) @floatFromInt(o.rank[std.mem.findMax(f32, y)]) else y[0];
    }

    fn clampP(p: f32) f64 {
        return @max(@as(f64, p), 1e-7);
    }
};

/// One trained network and the rows it did not train on.
pub const Fold = struct {
    tr: *const recipe.Trained,
    t: *const table.Table,
    /// Table-encoded rows, `t.width()` each: the out-of-sample rows first, then the background
    /// rows (training rows, for SHAP's absent columns).
    x: []const f32,
    /// The out-of-sample rows' targets, `t.outputs()` each.
    y: []const f32,
    /// The out-of-sample rows' rows in the data file.
    rows: []const u32,
    n_bg: usize,
    fold: u32,
};

const ColAcc = struct {
    w1: f64 = 0,
    /// The column's table inputs, summed over models (for `w1_abs_mean`).
    inputs: f64 = 0,
    shap_abs: f64 = 0,
    /// Per model: the mean drop; and the last model's sd over shuffles.
    perm: std.ArrayList(f64) = .empty,
    perm_sd: f64 = std.math.nan(f64),
};

const InAcc = struct {
    column: []u8,
    w1: f64 = 0,
};

/// Takes each fold's network and writes the per-row files as it goes; `finish` writes
/// `features.csv`.
pub const Collector = struct {
    gpa: Allocator,
    run: *record.Run,
    flags: Flags,
    ids: *const Ids,
    preds: record.Table,
    shap: ?record.Table = null,
    weights: ?record.Table = null,
    shap_left: ?usize,
    shap_n: usize = 0,
    models: usize = 0,
    cols: std.array_hash_map.String(ColAcc) = .empty,
    inputs: std.array_hash_map.String(InAcc) = .empty,
    /// The out-of-sample score so far: rows right (classes) or squared error (numbers).
    right: f64 = 0,
    sq: f64 = 0,
    scored: usize = 0,
    classes: ?bool = null,

    pub fn init(gpa: Allocator, run: *record.Run, flags: Flags, ids: *const Ids) !Collector {
        var preds = try run.table("predictions.csv", record.headers.predictions);
        errdefer preds.abandon();
        var c: Collector = .{ .gpa = gpa, .run = run, .flags = flags, .ids = ids, .preds = preds, .shap_left = if (flags.shap_rows == 0) null else flags.shap_rows };
        if (flags.shap) c.shap = try run.table("shap.csv", record.headers.shap);
        errdefer if (c.shap) |*t| t.abandon();
        if (flags.weights != .off) c.weights = try run.table("weights.csv", record.headers.weights);
        return c;
    }

    pub fn deinit(c: *Collector) void {
        for (c.cols.keys(), c.cols.values()) |k, *v| {
            c.gpa.free(k);
            v.perm.deinit(c.gpa);
        }
        c.cols.deinit(c.gpa);
        for (c.inputs.keys(), c.inputs.values()) |k, v| {
            c.gpa.free(k);
            c.gpa.free(v.column);
        }
        c.inputs.deinit(c.gpa);
    }

    /// The metric of the score: `accuracy` (classes) or `rmse` (numbers).
    pub fn metric(c: *const Collector) []const u8 {
        return if (c.classes orelse true) "accuracy" else "rmse";
    }

    /// The out-of-sample score over every row added.
    pub fn score(c: *const Collector) ?f64 {
        if (c.scored == 0) return null;
        const n: f64 = @floatFromInt(c.scored);
        return if (c.classes.?) c.right / n else @sqrt(c.sq / n);
    }

    pub fn add(c: *Collector, f: Fold) !void {
        const gpa = c.gpa;
        const t = f.t;
        var outs: Outputs = try .init(gpa, t);
        defer outs.deinit(gpa);
        c.classes = outs.classes;
        const w = t.width();
        const n = f.rows.len;
        const nc = t.columns.len;
        // Each column's inputs: [off[c], off[c + 1]).
        const off = try gpa.alloc(usize, nc + 1);
        defer gpa.free(off);
        off[0] = 0;
        for (t.columns, 0..) |col, i| off[i + 1] = off[i] + col.width();
        for (t.columns) |col| {
            const r = try c.cols.getOrPut(gpa, col.name);
            if (!r.found_existing) {
                r.key_ptr.* = try gpa.dupe(u8, col.name);
                r.value_ptr.* = .{};
            }
            r.value_ptr.inputs += @floatFromInt(col.width());
        }

        // --- predictions and the score ---
        const net = try gpa.alloc(f32, n * outs.net);
        defer gpa.free(net);
        try f.tr.predict(gpa, f.x[0 .. n * w], n, net);
        var pred: [64]f64 = undefined;
        var raw: [64]f64 = undefined;
        if (outs.k > pred.len) return error.TooManyClassesToRecord;
        for (0..n) |i| {
            const y = f.y[i * outs.net ..][0..outs.net];
            outs.convert(net[i * outs.net ..][0..outs.net], pred[0..outs.k], raw[0..outs.k]);
            for (0..outs.k) |o| {
                try c.preds.int(f.rows[i]);
                try c.preds.cell(c.ids.get(f.rows[i]));
                try c.preds.int(f.fold);
                try c.preds.cell("out");
                try c.preds.num(outs.label(y));
                try c.preds.int(o);
                try c.preds.num(pred[o]);
                try c.preds.num(raw[o]);
                try c.preds.end();
            }
            if (outs.classes) {
                c.right += @floatFromInt(@intFromBool(std.mem.findMax(f32, net[i * outs.net ..][0..outs.net]) == std.mem.findMax(f32, y)));
            } else c.sq += (net[i] - y[0]) * (net[i] - y[0]);
        }
        c.scored += n;

        var ctx: Ctx = .{ .gpa = gpa, .f = f, .outs = outs, .off = off, .w = w };

        // --- permutation importance, a column at a time ---
        if (c.flags.perm != 0) {
            ctx.work = try gpa.dupe(f32, f.x[0 .. n * w]);
            defer gpa.free(ctx.work);
            const mean = try gpa.alloc(f64, nc);
            defer gpa.free(mean);
            const sd = try gpa.alloc(f64, nc);
            defer gpa.free(sd);
            _ = try inspect.permutation(gpa, n, nc, c.flags.perm, c.models + 1, outs.classes, .{ .ctx = &ctx, .score = Ctx.permScore }, mean, sd);
            for (t.columns, mean, sd) |col, m, s| {
                const acc = c.cols.getPtr(col.name).?;
                try acc.perm.append(gpa, m);
                acc.perm_sd = s;
            }
        }

        // --- SHAP per column, against background training rows ---
        if (c.shap != null and f.n_bg > 0) {
            const take = if (c.shap_left) |left| @min(left, n) else n;
            if (take > 0) {
                const who = try gpa.alloc(u32, take);
                defer gpa.free(who);
                for (who, 0..) |*x, i| x.* = @intCast(i);
                const bg = try gpa.alloc(u32, f.n_bg);
                defer gpa.free(bg);
                for (bg, 0..) |*x, i| x.* = @intCast(n + i);
                const per = nc + 1;
                const phi = try gpa.alloc(f64, take * outs.k * per);
                defer gpa.free(phi);
                try inspect.samplingShap(gpa, .{ .ctx = &ctx, .n_cols = nc, .width = outs.k, .eval = Ctx.mixed }, who, bg, c.flags.shap_samples, 0x5eed + c.models, phi);
                const tab = &c.shap.?;
                for (0..take) |i| for (0..outs.k) |o| {
                    for (phi[(i * outs.k + o) * per ..][0..per], 0..) |v, col| {
                        try tab.int(f.rows[i]);
                        try tab.cell(c.ids.get(f.rows[i]));
                        try tab.int(f.fold);
                        try tab.int(o);
                        try tab.cell(if (col < nc) t.columns[col].name else "(bias)");
                        try tab.num(v);
                        try tab.end();
                        if (col < nc) c.cols.getPtr(t.columns[col].name).?.shap_abs += @abs(v);
                    }
                    c.shap_n += 1;
                };
                if (c.shap_left) |*left| left.* -= take;
            }
        }

        // --- the first layer's weights ---
        try c.firstLayer(f, off);
        c.models += 1;
    }

    fn firstLayer(c: *Collector, f: Fold, off: []const usize) !void {
        const gpa = c.gpa;
        const s = f.tr.spec;
        const l0 = s.layers[0];
        if (l0.conv != null) return; // a grid's first layer is a block: no weight per input
        const names = try f.t.inputNames(gpa);
        defer table.Table.freeNames(gpa, names);
        const per: usize = 1 + 2 * @as(usize, f.tr.encoding.fourier);
        const n_in = s.inputs;
        const h = l0.width;
        const pc = s.paramCount();
        // Which column each table input belongs to.
        const col_of = try gpa.alloc(usize, names.len);
        defer gpa.free(col_of);
        for (0..f.t.columns.len) |ci| for (off[ci]..off[ci + 1]) |ti| {
            col_of[ti] = ci;
        };
        const nets = f.tr.networks;
        for (0..nets) |p| {
            const wts = f.tr.params[p * pc ..][0 .. h * n_in];
            const write = c.weights != null and (c.flags.weights == .all or (c.models == 0 and p == 0));
            for (0..h) |neuron| for (0..n_in) |j| {
                const ti = j / per;
                const v = wts[neuron * n_in + j];
                const col_name = f.t.columns[col_of[ti]].name;
                if (write) {
                    const tab = &c.weights.?;
                    try tab.int(f.fold);
                    try tab.int(p);
                    try tab.int(0);
                    try tab.cell(names[ti]);
                    try tab.cell(col_name);
                    try tab.int(neuron);
                    try tab.num(v);
                    try tab.end();
                }
                const a = @abs(@as(f64, v)) / @as(f64, @floatFromInt(nets));
                c.cols.getPtr(col_name).?.w1 += a;
                const r = try c.inputs.getOrPut(gpa, names[ti]);
                if (!r.found_existing) {
                    r.key_ptr.* = try gpa.dupe(u8, names[ti]);
                    r.value_ptr.* = .{ .column = try gpa.dupe(u8, col_name) };
                }
                r.value_ptr.w1 += a;
            };
        }
    }

    /// Close the per-row files and write `features.csv`.
    pub fn finish(c: *Collector) !void {
        try c.preds.close();
        if (c.shap) |*t| try t.close();
        if (c.weights) |*t| try t.close();
        var t = try c.run.table("features.csv", record.headers.features);
        const models: f64 = @floatFromInt(@max(c.models, 1));
        const nan = std.math.nan(f64);
        for (c.cols.keys(), c.cols.values()) |name, acc| {
            // The sum grows with the column's inputs (a text column has one per value); the
            // mean per input does not.
            try row(&t, name, "(column)", "w1_abs", acc.w1 / models, nan, "in");
            if (acc.inputs > 0) try row(&t, name, "(column)", "w1_abs_mean", acc.w1 / acc.inputs, nan, "in");
            if (c.shap_n != 0) try row(&t, name, name, "shap_mean_abs", acc.shap_abs / @as(f64, @floatFromInt(c.shap_n)), nan, "out");
            const p = acc.perm.items;
            if (p.len == 1) {
                try row(&t, name, name, "perm_drop", p[0], acc.perm_sd, "out");
            } else if (p.len > 1) {
                var sum: f64 = 0;
                for (p) |v| sum += v;
                const mean = sum / @as(f64, @floatFromInt(p.len));
                var ss: f64 = 0;
                for (p) |v| ss += (v - mean) * (v - mean);
                try row(&t, name, name, "perm_drop", mean, @sqrt(ss / @as(f64, @floatFromInt(p.len - 1))), "out");
            }
        }
        for (c.inputs.keys(), c.inputs.values()) |name, acc| try row(&t, acc.column, name, "w1_abs", acc.w1 / models, nan, "in");
        try t.close();
    }

    fn row(t: *record.Table, column: []const u8, input: []const u8, measure: []const u8, value: f64, sd: f64, sample: []const u8) !void {
        try t.cell(column);
        try t.cell(input);
        try t.cell(measure);
        try t.num(value);
        try t.num(sd);
        try t.cell(sample);
        try t.end();
    }
};

/// One fold's network asked about rearranged rows, for `inspect`.
const Ctx = struct {
    gpa: Allocator,
    f: Fold,
    outs: Outputs,
    off: []const usize,
    w: usize,
    work: []f32 = &.{},

    fn copyColumn(ctx: *const Ctx, dst: []f32, c: usize, src_row: usize) void {
        const a = ctx.off[c];
        const b = ctx.off[c + 1];
        @memcpy(dst[a..b], ctx.f.x[src_row * ctx.w ..][a..b]);
    }

    /// Accuracy (classes, higher is better) or mean squared error (numbers, lower is better)
    /// of the out-of-sample rows with column `col` taken from rows `order`.
    fn permScore(p: *anyopaque, col: ?usize, order: []const u32) anyerror!f64 {
        const ctx: *Ctx = @ptrCast(@alignCast(p));
        const n = ctx.f.rows.len;
        if (col) |c| for (order, 0..) |src, i| ctx.copyColumn(ctx.work[i * ctx.w ..][0..ctx.w], c, src);
        defer if (col) |c| for (0..n) |i| ctx.copyColumn(ctx.work[i * ctx.w ..][0..ctx.w], c, i);
        const k = ctx.outs.net;
        const net = try ctx.gpa.alloc(f32, n * k);
        defer ctx.gpa.free(net);
        try ctx.f.tr.predict(ctx.gpa, ctx.work, n, net);
        var total: f64 = 0;
        for (0..n) |i| {
            const y = ctx.f.y[i * k ..][0..k];
            if (ctx.outs.classes) {
                total += @floatFromInt(@intFromBool(std.mem.findMax(f32, net[i * k ..][0..k]) == std.mem.findMax(f32, y)));
            } else total += (net[i] - y[0]) * (net[i] - y[0]);
        }
        return total / @as(f64, @floatFromInt(n));
    }

    /// `inspect.Model.eval`: mixed rows built column by column from `f.x`'s rows.
    fn mixed(p: *anyopaque, from: []const u32, out: []f64) anyerror!void {
        const ctx: *Ctx = @ptrCast(@alignCast(p));
        const nc = ctx.off.len - 1;
        const m = from.len / nc;
        const buf = try ctx.gpa.alloc(f32, m * ctx.w);
        defer ctx.gpa.free(buf);
        for (0..m) |j| for (0..nc) |c| ctx.copyColumn(buf[j * ctx.w ..][0..ctx.w], c, from[j * nc + c]);
        const k = ctx.outs.net;
        const net = try ctx.gpa.alloc(f32, m * k);
        defer ctx.gpa.free(net);
        try ctx.f.tr.predict(ctx.gpa, buf, m, net);
        var pred: [64]f64 = undefined;
        for (0..m) |j| ctx.outs.convert(net[j * k ..][0..k], pred[0..ctx.outs.k], out[j * ctx.outs.k ..][0..ctx.outs.k]);
    }
};
