// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What zarbor's `train` and `cv` put in a run record (src/record.zig, docs/runs.md): the
//! record flags, and a `Collector` that takes each fitted model with the rows it did not train
//! on and writes `predictions.csv`, `shap.csv` and `features.csv`.

const std = @import("std");
const zarbor = @import("zarbor");
const build_info = @import("build_info");
const record = zarbor.record;
const data = zarbor.data;
const explain = zarbor.explain;
const model = zarbor.model;
const Pool = zarbor.pool.Pool;
const Allocator = std.mem.Allocator;

pub const usage =
    \\run record (docs/runs.md): every run writes runs/<id>/ and a line in runs/index.csv
    \\  --runs=DIR            where records go (default: runs/ beside --save, else ./runs)
    \\  --no-record           write no record
    \\  --record-shap=out|off SHAP values of the out-of-sample rows (default out)
    \\  --record-shap-rows=N  at most N rows of SHAP values (default 5000, 0 = all)
    \\  --record-perm=N       permutation importance: N shuffles of each column of the
    \\                        out-of-sample rows (default 5, 0 = off)
    \\  --id-col=NAME         carry this column into the record's per-row files
    \\
;

pub const Flags = struct {
    runs: ?[]const u8 = null,
    off: bool = false,
    shap: bool = true,
    shap_rows: usize = 5000,
    perm: usize = 5,
    id_col: ?[]const u8 = null,

    /// True when `key` is a record flag, now taken.
    pub fn take(f: *Flags, key: []const u8, val: []const u8) !bool {
        if (std.mem.eql(u8, key, "runs")) {
            f.runs = val;
        } else if (std.mem.eql(u8, key, "no-record")) {
            f.off = val.len == 0 or std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "record-shap")) {
            if (std.mem.eql(u8, val, "out")) f.shap = true else if (std.mem.eql(u8, val, "off")) f.shap = false else return error.BadRecordShap;
        } else if (std.mem.eql(u8, key, "record-shap-rows")) {
            f.shap_rows = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "record-perm")) {
            f.perm = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "id-col")) {
            f.id_col = val;
        } else return false;
        return true;
    }
};

/// Start a record, or null under `--no-record`. `skip` is the number of words between the
/// program name and the arguments (1 for a subcommand such as `cv`).
pub fn begin(
    gpa: Allocator,
    io: std.Io,
    init: std.process.Init,
    f: Flags,
    tool: []const u8,
    skip: usize,
    data_path: []const u8,
    save_path: ?[]const u8,
) !?record.Run {
    if (f.off) return null;
    const arena = init.arena.allocator();
    const all = try init.minimal.args.toSlice(arena);
    const from = @min(all.len, 1 + skip);
    const args = try arena.alloc([]const u8, all.len - from);
    for (args, all[from..]) |*d, s| d.* = s;
    const root = f.runs orelse blk: {
        const sp = save_path orelse break :blk "runs";
        const dir = std.Io.Dir.path.dirname(sp) orelse break :blk "runs";
        break :blk try std.Io.Dir.path.join(arena, &.{ dir, "runs" });
    };
    return try record.Run.begin(gpa, io, .{
        .root = root,
        .tool = tool,
        .args = args,
        .data_path = data_path,
        .version = build_info.version,
        .commit = build_info.commit,
    });
}

/// `cv`'s fold hook into a `Collector`: each fold's model, explained on its scored rows.
/// Fold numbers run on across repeats (`base` = repeat x folds).
pub const FoldRecorder = struct {
    gpa: Allocator,
    col: *Collector,
    full: *const data.Dataset,
    ids: *const Ids,
    base: u32 = 0,

    pub fn hook(fr: *FoldRecorder) zarbor.cv.FoldHook {
        return .{ .ctx = fr, .call = call };
    }

    fn call(ctx: *anyopaque, fold: u32, m: *const zarbor.fitted.Fitted, valid: *const data.Dataset, rows: []const u32) anyerror!void {
        const fr: *FoldRecorder = @ptrCast(@alignCast(ctx));
        var b = try m.toBundle(fr.gpa, try data.Schema.fromDataset(fr.gpa, fr.full));
        defer zarbor.fitted.Fitted.releaseBundle(&b);
        try fr.col.add(&b, valid, rows, fr.base + fold, fr.ids);
    }
};

/// One text per row of the data file, from `--id-col`; empty without one.
pub const Ids = struct {
    gpa: Allocator,
    vals: [][]u8 = &.{},

    pub fn from(gpa: Allocator, frame: *const data.Frame, name: ?[]const u8) !Ids {
        const n = name orelse return .{ .gpa = gpa };
        const c = frame.columnIndex(n) orelse return error.IdColumnNotFound;
        const vals = try gpa.alloc([]u8, frame.n_rows);
        var made: usize = 0;
        errdefer {
            for (vals[0..made]) |v| gpa.free(v);
            gpa.free(vals);
        }
        for (vals, 0..) |*v, r| {
            const x = frame.values[c][r];
            v.* = if (std.math.isNan(x))
                try gpa.dupe(u8, "")
            else if (frame.kinds[c] == .categorical)
                try gpa.dupe(u8, frame.levels[c][@intFromFloat(x)]) // zsnag:ok: a categorical value is its level's index
            else
                try gpa.print("{d}", .{x});
            made += 1;
        }
        return .{ .gpa = gpa, .vals = vals };
    }

    pub fn deinit(ids: *Ids) void {
        for (ids.vals) |v| ids.gpa.free(v);
        ids.gpa.free(ids.vals);
    }

    pub fn get(ids: *const Ids, row: usize) []const u8 {
        return if (row < ids.vals.len) ids.vals[row] else "";
    }
};

/// Takes each model with its out-of-sample rows (`train`: one, the holdout; `cv`: one per fold)
/// and writes the record's per-row files as it goes; `finish` writes `features.csv`.
pub const Collector = struct {
    gpa: Allocator,
    run: *record.Run,
    pool: *Pool,
    flags: Flags,
    /// The training config: its metric scores permutation importance.
    cfg: zarbor.config.Config,
    names: []const []const u8,
    preds: record.Table,
    /// Permutation importance per model, model-major: the mean drop, and its sd over shuffles.
    perm_mean: std.ArrayList(f64) = .empty,
    perm_sd: std.ArrayList(f64) = .empty,
    shap: ?record.Table = null,
    /// SHAP rows still allowed by `--record-shap-rows` (null: no cap).
    shap_left: ?usize,
    /// Importance per model, model-major (`n_features` each).
    imp: std.ArrayList(explain.Importance) = .empty,
    /// Sum of |SHAP| per feature over every explained row and output, and their count.
    shap_abs: []f64,
    shap_n: usize = 0,
    /// Why SHAP stopped, if it did: written to `run.csv`.
    shap_note: ?[]const u8 = null,

    pub fn init(gpa: Allocator, run: *record.Run, pool: *Pool, flags: Flags, cfg: zarbor.config.Config, names: []const []const u8) !Collector {
        var preds = try run.table("predictions.csv", record.headers.predictions);
        errdefer preds.abandon();
        const shap_abs = try gpa.alloc(f64, names.len);
        @memset(shap_abs, 0);
        errdefer gpa.free(shap_abs);
        var c: Collector = .{
            .gpa = gpa,
            .run = run,
            .pool = pool,
            .flags = flags,
            .cfg = cfg,
            .names = names,
            .preds = preds,
            .shap_left = if (flags.shap_rows == 0) null else flags.shap_rows,
            .shap_abs = shap_abs,
        };
        if (flags.shap) c.shap = try run.table("shap.csv", record.headers.shap);
        return c;
    }

    pub fn deinit(c: *Collector) void {
        c.imp.deinit(c.gpa);
        c.perm_mean.deinit(c.gpa);
        c.perm_sd.deinit(c.gpa);
        c.gpa.free(c.shap_abs);
    }

    /// One model and the rows it did not train on: `ds` holds them, `rows[i]` is `ds` row i's
    /// row in the data file, `fold` is 0 for a holdout.
    pub fn add(c: *Collector, b: *const model.Bundle, ds: *const data.Dataset, rows: []const u32, fold: u32, ids: *const Ids) !void {
        std.debug.assert(rows.len == ds.n_rows);
        const k = b.width();
        const n = ds.n_rows;
        const pred = try c.gpa.alloc(f32, n * k);
        defer c.gpa.free(pred);
        const raw = try c.gpa.alloc(f32, n * k);
        defer c.gpa.free(raw);
        b.predict(c.pool, ds, pred);
        b.predictRaw(c.pool, ds, raw);
        for (0..n) |i| for (0..k) |o| {
            const t = &c.preds;
            try t.int(rows[i]);
            try t.cell(ids.get(rows[i]));
            try t.int(fold);
            try t.cell("out");
            try t.num(ds.labels[i]);
            try t.int(o);
            try t.num(pred[i * k + o]);
            try t.num(raw[i * k + o]);
            try t.end();
        };

        if (b.kind != .linear) {
            const imp = try c.imp.addManyAsSlice(c.gpa, c.names.len);
            explain.importance(b.trees, .hessian, imp) catch |err| {
                c.imp.shrinkRetainingCapacity(c.imp.items.len - c.names.len);
                return err;
            };
        }

        if (c.flags.perm != 0) try c.permutation(b, ds);

        if (c.shap == null) return;
        const take =if (c.shap_left) |left| @min(left, n) else n;
        if (take == 0) return;
        var sub: ?data.Dataset = null;
        if (take < n) {
            const first = try c.gpa.alloc(u32, take);
            defer c.gpa.free(first);
            for (first, 0..) |*x, i| x.* = @intCast(i);
            sub = try data.subset(c.gpa, ds, first);
        }
        defer if (sub) |*s| s.deinit();
        const sds = if (sub) |*s| s else ds;
        const per = c.names.len + 1;
        const phi = try c.gpa.alloc(f64, take * k * per);
        defer c.gpa.free(phi);
        explain.bundleShap(c.gpa, c.pool, b, sds, .hessian, phi) catch |err| {
            c.shap_note = @errorName(err);
            try c.shap.?.close();
            c.shap = null;
            return;
        };
        const t = &c.shap.?;
        for (0..take) |i| for (0..k) |o| {
            const vals = phi[(i * k + o) * per ..][0..per];
            for (vals, 0..) |v, f| {
                try t.int(rows[i]);
                try t.cell(ids.get(rows[i]));
                try t.int(fold);
                try t.int(o);
                try t.cell(if (f < c.names.len) c.names[f] else "(bias)");
                try t.num(v);
                try t.end();
                if (f < c.names.len) c.shap_abs[f] += @abs(v);
            }
            c.shap_n += 1;
        };
        if (c.shap_left) |*left| left.* -= take;
    }

    /// Permutation importance of every feature on `ds` (the model's out-of-sample rows), scored
    /// by the training config's metric: one shuffled copy of the rows, a column at a time.
    fn permutation(c: *Collector, b: *const model.Bundle, ds: *const data.Dataset) !void {
        const n = ds.n_rows;
        const all = try c.gpa.alloc(u32, n);
        defer c.gpa.free(all);
        for (all, 0..) |*x, i| x.* = @intCast(i);
        var work = try data.subset(c.gpa, ds, all);
        defer work.deinit();
        const pred = try c.gpa.alloc(f32, n * b.width());
        defer c.gpa.free(pred);
        var ctx: PermCtx = .{ .c = c, .b = b, .src = ds, .work = &work, .identity = all, .pred = pred };
        const nf = c.names.len;
        const mean = try c.perm_mean.addManyAsSlice(c.gpa, nf);
        const sd = try c.perm_sd.addManyAsSlice(c.gpa, nf);
        const seed = c.perm_mean.items.len; // a different shuffle per model
        _ = try zarbor.inspect.permutation(c.gpa, n, nf, c.flags.perm, seed, c.cfg.evalMetric().higherIsBetter(), .{ .ctx = &ctx, .score = PermCtx.score }, mean, sd);
    }

    const PermCtx = struct {
        c: *Collector,
        b: *const model.Bundle,
        src: *const data.Dataset,
        work: *data.Dataset,
        identity: []const u32,
        pred: []f32,

        fn score(ctx: *anyopaque, col: ?usize, order: []const u32) anyerror!f64 {
            const p: *PermCtx = @ptrCast(@alignCast(ctx));
            if (col) |f| p.work.copyFeatureFrom(f, p.src, order);
            defer if (col) |f| p.work.copyFeatureFrom(f, p.src, p.identity);
            p.b.predict(p.c.pool, p.work, p.pred);
            return zarbor.cv.holdoutScore(p.c.gpa, p.c.cfg, p.pred, p.work.labels, p.work.weights);
        }
    };

    /// Close the per-row files and write `features.csv`: the trees' importance (from the
    /// training statistics, `in`; mean and sd over models) and mean |SHAP| (`out`).
    pub fn finish(c: *Collector) !void {
        try c.preds.close();
        if (c.shap) |*t| try t.close();
        if (c.shap_note) |note| try c.run.put("shap_skipped", note);
        var t = try c.run.table("features.csv", record.headers.features);
        const nf = c.names.len;
        const n_models = c.imp.items.len / @max(nf, 1);
        for (c.names, 0..) |name, f| {
            if (n_models != 0) {
                const fields = [_]struct { m: []const u8, get: *const fn (explain.Importance) f64 }{
                    .{ .m = "gain", .get = getGain },
                    .{ .m = "cover", .get = getCover },
                    .{ .m = "splits", .get = getSplits },
                };
                for (fields) |fd| {
                    var sum: f64 = 0;
                    for (0..n_models) |m| sum += fd.get(c.imp.items[m * nf + f]);
                    const mean = sum / @as(f64, @floatFromInt(n_models));
                    var ss: f64 = 0;
                    for (0..n_models) |m| {
                        const d = fd.get(c.imp.items[m * nf + f]) - mean;
                        ss += d * d;
                    }
                    try row(&t, name, fd.m, mean, if (n_models > 1) @sqrt(ss / @as(f64, @floatFromInt(n_models - 1))) else std.math.nan(f64), "in");
                }
            }
            if (c.shap_n != 0) try row(&t, name, "shap_mean_abs", c.shap_abs[f] / @as(f64, @floatFromInt(c.shap_n)), std.math.nan(f64), "out");
            // One model: the sd over shuffles. Several (folds): the sd of the folds' means.
            const n_perm = c.perm_mean.items.len / @max(nf, 1);
            if (n_perm == 1) {
                try row(&t, name, "perm_drop", c.perm_mean.items[f], c.perm_sd.items[f], "out");
            } else if (n_perm > 1) {
                var sum: f64 = 0;
                for (0..n_perm) |m| sum += c.perm_mean.items[m * nf + f];
                const mean = sum / @as(f64, @floatFromInt(n_perm));
                var ss: f64 = 0;
                for (0..n_perm) |m| ss += (c.perm_mean.items[m * nf + f] - mean) * (c.perm_mean.items[m * nf + f] - mean);
                try row(&t, name, "perm_drop", mean, @sqrt(ss / @as(f64, @floatFromInt(n_perm - 1))), "out");
            }
        }
        try t.close();
    }

    fn row(t: *record.Table, name: []const u8, measure: []const u8, value: f64, sd: f64, sample: []const u8) !void {
        try t.cell(name);
        try t.cell(name);
        try t.cell(measure);
        try t.num(value);
        try t.num(sd);
        try t.cell(sample);
        try t.end();
    }

    fn getGain(x: explain.Importance) f64 {
        return x.gain;
    }
    fn getCover(x: explain.Importance) f64 {
        return x.cover;
    }
    fn getSplits(x: explain.Importance) f64 {
        return @floatFromInt(x.splits);
    }
};
