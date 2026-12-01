// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zarbor cv`: k-fold cross-validation from the command line (see zarbor.cv).

const std = @import("std");
const common = @import("common.zig");
const runrec = @import("runrec.zig");
const builtin = @import("builtin");
const zarbor = @import("zarbor");
const args = @import("args.zig");
const config = zarbor.config;
const data = zarbor.data;
const pool_mod = zarbor.pool;
const csv = zarbor.csv;
const csv_profile = zarbor.csv_profile;
const cv = zarbor.cv;
const assignGroupFolds = cv.assignGroupFolds;
const assignFolds = cv.assignFolds;
const crossValidate = cv.crossValidate;

const usage =
    \\usage: zarbor cv <train.csv> --label=<column> [options]
    \\
    \\  --folds=N           number of folds (default 5)
    \\  --fold-seed=N       seed for the fold assignment (default 1)
    \\  --repeats=N         re-run with N consecutive fold seeds and report
    \\                      the spread (default 1). One fold assignment on a
    \\                      small table is mostly noise; this is how you find
    \\                      out whether a difference survives it.
    \\  --weight-col=NAME   per-row weights (numeric, >= 0); dropped as a feature
    \\  --init-col=NAME     per-row starting raw score (one per class under softmax,
    \\                      comma-separated); dropped as a feature
    \\  --group-col=NAME    keep rows sharing this column's value in the
    \\                      same fold, and drop it as a feature. Required
    \\                      whenever a unit appears more than once (a panel,
    \\                      repeated measures) or CV measures memory, not
    \\                      generalisation.
    \\  --label=NAME        target column (required)
    \\  --pos-label=NAME    class of a string target to encode as 1
    \\  --drop=NAME         exclude a column; repeatable
    \\  --oof=FILE          write the out-of-fold predictions as CSV
    \\  --extra-train=FILE  more labelled rows (e.g. a competition's original
    \\                      dataset) that train in every fold and are never
    \\                      scored; same columns, dropped ones may be absent
    \\  --extra-weight=W    weight of each --extra-train row (default 1)
    \\  --max-bytes=N       CSV size cap in bytes (default 1<<31)
    \\  --quiet=1           print only the summary line
    \\
    \\Every Config flag works here too, so a search can vary the model
    \\without changing anything else:
    \\  zarbor cv train.csv --label=y --n_rounds=500 --max_depth=4 --lambda=45
    \\
    \\Folds are stratified on the label for a classification objective, so
    \\each fold holds the same class balance as the whole file.
    \\
    \\--early_stopping_rounds=N stops each fold's boosting on a tenth of its own
    \\training rows (grouped and stratified like the folds), never on the rows
    \\it is scored on, and reports the rounds kept.
    \\
++ runrec.usage;

pub fn run(init: std.process.Init, gpa: std.mem.Allocator, out: *std.Io.Writer) !void {
    const io = init.io;

    var cfg: config.Config = .{};
    var csv_path: ?[]const u8 = null;
    var label: ?[]const u8 = null;
    var pos_label: ?[]const u8 = null;
    var oof_path: ?[]const u8 = null;
    var max_bytes: usize = 1 << 31;
    var n_folds: u32 = 5;
    var fold_seed: u64 = 1;
    var repeats: u32 = 1;
    var group_col: ?[]const u8 = null;
    var weight_col: ?[]const u8 = null;
    var init_col: ?[]const u8 = null;
    var extra_path: ?[]const u8 = null;
    var extra_weight: f32 = 1;
    var quiet = false;
    var rec_flags: runrec.Flags = .{};

    var drops: std.ArrayList([]const u8) = .empty;
    defer drops.deinit(gpa);
    var explicit: std.ArrayList([]const u8) = .empty;
    defer explicit.deinit(gpa);

    var it = args.Iterator.init(init.minimal.args, 1);
    while (it.next()) |arg| {
        const flag = switch (arg) {
            .positional => |p| {
                csv_path = p;
                continue;
            },
            .bare => |b| {
                if (try rec_flags.take(b, "")) continue;
                // `--help`, or a flag missing its `=value`: show what is accepted.
                try out.writeAll(usage);
                try out.flush();
                return error.FlagNeedsValue;
            },
            .flag => |f| f,
        };
        const key, const val = .{ flag.key, flag.val };
        if (std.mem.eql(u8, key, "label")) {
            label = val;
        } else if (std.mem.eql(u8, key, "pos-label")) {
            pos_label = val;
        } else if (std.mem.eql(u8, key, "drop")) {
            try drops.append(gpa, val);
        } else if (std.mem.eql(u8, key, "folds")) {
            n_folds = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, key, "fold-seed")) {
            fold_seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "group-col")) {
            group_col = val;
        } else if (std.mem.eql(u8, key, "weight-col")) {
            weight_col = val;
        } else if (std.mem.eql(u8, key, "init-col")) {
            init_col = val;
        } else if (std.mem.eql(u8, key, "extra-train")) {
            extra_path = val;
        } else if (std.mem.eql(u8, key, "extra-weight")) {
            extra_weight = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, key, "oof")) {
            oof_path = val;
        } else if (std.mem.eql(u8, key, "max-bytes")) {
            max_bytes = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "repeats")) {
            repeats = try std.fmt.parseInt(u32, val, 10);
            if (repeats == 0) return error.RepeatsMustBePositive;
        } else if (std.mem.eql(u8, key, "quiet")) {
            quiet = std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
        } else if (try rec_flags.take(key, val)) {
            // a run-record flag (runrec.zig)
        } else if (try config.applyFlag(&cfg, key, val)) {
            try explicit.append(gpa, key);
        } else {
            try out.print("unknown flag: --{s}\n\n", .{key});
            try out.writeAll(usage);
            try out.flush();
            return error.UnknownFlag;
        }
    }

    const path = csv_path orelse {
        try out.writeAll(usage);
        try out.flush();
        return error.NoInput;
    };
    const target = label orelse {
        try out.writeAll(usage);
        try out.flush();
        return error.NoLabel;
    };
    if (n_folds < 2) return error.TooFewFolds;

    // Per-round validation output would be one block per fold and says
    // nothing the fold summary does not.
    cfg.set("verbose_eval", 0);

    const pool = try pool_mod.Pool.init(gpa, cfg.n_threads);
    defer pool.deinit();

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    var frame = try data.readCsv(gpa, io, pool, path, max_bytes);
    var frame_live = true;
    defer if (frame_live) frame.deinit();
    try data.checkShape(&frame, out);

    if (!quiet) {
        const stats = try csv_profile.profile(gpa, &frame);
        defer gpa.free(stats);
        try csv_profile.writeSummary(out, &frame, stats);
    }

    const label_col = frame.columnIndex(target) orelse return error.LabelColumnNotFound;
    try common.checkDrops(out, &frame, drops.items);
    var rec = try runrec.begin(gpa, io, init, rec_flags, "zarbor-cv", 1, path, null);
    defer if (rec) |*r| r.deinit();
    var ids: runrec.Ids = if (rec != null) try .from(gpa, &frame, rec_flags.id_col) else .{ .gpa = gpa };
    defer ids.deinit();
    // `--extra-train`: rows appended after the file's own, which train in every fold and are
    // never scored. Folds are dealt over the file's rows alone, so they match a run without it.
    var n_scored = frame.n_rows;
    if (extra_path) |ep| {
        if (group_col != null) return error.ExtraTrainWithGroups;
        n_scored = try common.appendExtra(gpa, io, pool, out, &frame, ep, max_bytes, drops.items);
    }

    // The grouping column is a label on the rows, never a feature: leaving a
    // ZIP or subject id in the matrix invites the model to memorise it.
    // A weight column is read with the label and is never a feature.
    var weight_idx: ?usize = null;
    if (weight_col) |name| {
        weight_idx = frame.columnIndex(name) orelse return error.WeightColumnNotFound;
        try drops.append(gpa, name);
    }
    // Starting-score columns (one, or one per class) are read with the label, never features.
    var init_idx: std.ArrayList(usize) = .empty;
    defer init_idx.deinit(gpa);
    if (init_col) |names| {
        var it_names = std.mem.splitScalar(u8, names, ',');
        while (it_names.next()) |name| {
            try init_idx.append(gpa, frame.columnIndex(name) orelse return error.InitColumnNotFound);
            try drops.append(gpa, name);
        }
    }
    var group_idx: ?usize = null;
    if (group_col) |name| {
        group_idx = frame.columnIndex(name) orelse return error.GroupColumnNotFound;
        try drops.append(gpa, name);
    }

    var enc = try data.LabelEncoder.forObjective(gpa, &frame, label_col, pos_label, cfg.objective());
    defer enc.deinit();
    // Softmax: the label's classes are the model's, fixed before any fold or split can miss one.
    if (cfg.objective() == .softmax) cfg.setNumClass(@intCast(enc.classes.len));

    // `--bin_policy=auto`: choose once, by a 3-fold CV of each policy, before binning.
    if (cfg.bin.bin_policy == .auto) {
        var scores: [data.concrete_policies.len]zarbor.cv.PolicyScore = undefined;
        cfg.bin.bin_policy = try zarbor.cv.chooseBinPolicy(gpa, io, pool, &frame, cfg, .{ .col = label_col, .enc = &enc, .weight_col = weight_idx, .init_cols = init_idx.items }, drops.items, if (group_idx) |gi| frame.values[gi] else null, null, &scores);
        try zarbor.cv.writePolicyScores(out, &scores, cfg.bin.bin_policy);
    }

    // Bin once. Every fold is a `subset` of this matrix, which also means all
    // folds share one set of bin edges -- the edges are derived from feature
    // values only, never the label, so this leaks nothing.
    var full = data.quantise(gpa, pool, &frame, cfg.bin, .{ .col = label_col, .enc = &enc, .weight_col = weight_idx, .init_cols = init_idx.items }, drops.items) catch |err| {
        if (err == error.CategoricalTooWide) try data.explainWidth(out, &frame, cfg.bin, drops.items);
        return err;
    };
    defer full.deinit();
    if (extra_weight != 1 and extra_path == null) return error.ExtraWeightNeedsExtraTrain;
    try full.weighRowsFrom(n_scored, extra_weight);
    try enc.validate(full.labels, cfg.objective());
    cfg.applyForestFeatureDefault(full.n_features, explicit.items);

    // Past binning the frame is read for one column, the groups, once per repeat: keep a copy of
    // that and free the rest before the folds run.
    const groups: ?[]f32 = if (group_idx) |gi| try gpa.dupe(f32, frame.values[gi]) else null;
    defer if (groups) |g| gpa.free(g);
    frame.deinit();
    frame_live = false;
    const t_bin = std.Io.Timestamp.now(io, .awake).toNanoseconds();

    if (!quiet) {
        try out.print(
            \\data    {s}
            \\rows    {d}
            \\feats   {d}  (label "{s}")
            \\folds   {d}  (seed {d}{s})
            \\threads {d}
            \\build   {s}
            \\prep    {d} ms  (read + bin, paid once for all folds)
            \\
            \\
        , .{
            path,                                                                                 full.n_rows,
            full.n_features,                                                                      target,
            n_folds,                                                                              fold_seed,
            if (group_col != null) ", grouped" else if (cfg.classifies()) ", stratified" else "", pool.workerCount(),
            @tagName(builtin.mode),                                                               @divTrunc(t_bin - t0, 1_000_000),
        });
        try out.flush();
    }

    const oof = try gpa.alloc(f32, full.n_rows * cfg.width());
    defer gpa.free(oof);

    // Repeats loop *outside* the read and the bin, which is the whole point:
    // a fold assignment is a permutation of already-binned rows, so re-running
    // one costs a fit and nothing else. Doing it by relaunching the process
    // per seed -- which is what a shell loop does -- re-reads the CSV, rebuilds
    // every dictionary and re-quantises every column, N times over, for a
    // partition that never touched any of it.
    var pooled_buf: std.ArrayList(f64) = .empty;
    defer pooled_buf.deinit(gpa);
    // `--oof` names one partition, so it has to be one repeat's, and the
    // predictions and the fold ids must come from the *same* one. The `oof`
    // buffer is overwritten by every repeat, so keeping only the fold
    // assignment would silently pair the last repeat's predictions with the
    // first repeat's folds.
    var keep_fold: []u32 = &.{};
    defer if (keep_fold.len != 0) gpa.free(keep_fold);
    var keep_oof: []f32 = &.{};
    defer if (keep_oof.len != 0) gpa.free(keep_oof);
    var total_fit_ms: i64 = 0;

    // The record explains every fold's model on its scored rows, every repeat (fold numbers run
    // on: repeat x folds + fold). Starting-score columns would be missing from those models.
    const per_row = rec != null and init_idx.items.len == 0;
    var col: ?runrec.Collector = null;
    defer if (col) |*c| c.deinit();
    var schema_names: ?data.Schema = if (per_row) try data.Schema.fromDataset(gpa, &full) else null;
    defer if (schema_names) |*s| s.deinit();
    if (per_row) col = try runrec.Collector.init(gpa, &rec.?, pool, rec_flags, cfg, schema_names.?.names);
    var fold_rec: runrec.FoldRecorder = .{ .gpa = gpa, .col = if (col) |*c| c else undefined, .full = &full, .ids = &ids };

    for (0..repeats) |rep| {
        fold_rec.base = @intCast(rep * n_folds);
        const seed = fold_seed + rep;
        const fold_of = if (groups) |g|
            try assignGroupFolds(gpa, g, n_folds, seed)
        else
            try assignFolds(gpa, full.labels[0..n_scored], n_folds, seed, cfg.classifies());
        var keep_this = false;
        defer if (!keep_this) gpa.free(fold_of);

        const r = try crossValidate(gpa, io, pool, &full, cfg, fold_of, n_folds, .{
            .oof = oof,
            // Per-fold progress on every repeat is `n_folds` x N lines nobody reads.
            .progress = if (quiet or repeats > 1) null else out,
            .groups = groups,
            .early_stop_seed = seed,
            .on_fold = if (col != null) fold_rec.hook() else null,
        });
        try pooled_buf.append(gpa, r.pooled);
        total_fit_ms += r.fit_ms;

        if (repeats == 1) {
            if (!quiet) try out.writeAll("\n");
            try out.print("oof     {d:.6}   mean {d:.6}   sd {d:.6}   {d} ms\n", .{
                r.pooled, r.mean, r.sd, r.fit_ms,
            });
            if (r.stopped_early) try out.print(
                "rounds  {d:.0} per fold, stopped early on a nested slice; train with --n_rounds={d:.0}\n",
                .{ r.steps, r.steps },
            );
        } else if (!quiet) {
            try out.print("seed {d: <4} oof {d:.6}   folds mean {d:.6} sd {d:.6}\n", .{
                seed, r.pooled, r.mean, r.sd,
            });
        }

        // `--oof` describes one partition, so it can only mean the first.
        if (rep == 0 and oof_path != null) {
            keep_fold = fold_of;
            keep_this = true;
            keep_oof = try gpa.dupe(f32, oof);
        }
    }

    if (repeats > 1) {
        const pooled = pooled_buf.items;
        var sum: f64 = 0;
        var lo = pooled[0];
        var hi = pooled[0];
        for (pooled) |v| {
            sum += v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const mean = sum / @as(f64, @floatFromInt(pooled.len));
        var ss: f64 = 0;
        for (pooled) |v| ss += (v - mean) * (v - mean);
        const sd = @sqrt(ss / @as(f64, @floatFromInt(pooled.len)));
        if (!quiet) try out.writeAll("\n");
        try out.print(
            "repeats {d}   oof {d:.6}   sd {d:.6}   best {d:.6}   worst {d:.6}   {d} ms\n",
            .{ pooled.len, mean, sd, lo, hi, total_fit_ms },
        );
    }

    if (oof_path) |op| {
        // Both are the first repeat's, snapshotted together above.
        const fold_of = keep_fold;
        const oof_w = keep_oof;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const width = cfg.width();
        var line: [512]u8 = undefined;
        if (width == 1) {
            try buf.appendSlice(gpa, "fold,label,prediction\n");
        } else {
            // Softmax: one probability column per class, named by the class.
            try buf.appendSlice(gpa, "fold,label");
            for (enc.classes) |c| try buf.appendSlice(gpa, try std.fmt.bufPrint(&line, ",prediction_{s}", .{c}));
            try buf.appendSlice(gpa, "\n");
        }
        if (repeats > 1) try out.writeAll("note    --oof is the first repeat only\n");
        for (full.labels[0..fold_of.len], fold_of, 0..) |y, k, row| {
            try buf.appendSlice(gpa, try std.fmt.bufPrint(&line, "{d},{d}", .{ k, y }));
            for (oof_w[row * width ..][0..width]) |p| try buf.appendSlice(gpa, try std.fmt.bufPrint(&line, ",{d:.8}", .{p}));
            try buf.appendSlice(gpa, "\n");
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = buf.items });
        try out.print("wrote   {s}\n", .{op});
    }
    if (rec) |*r| {
        if (col) |*c| try c.finish() else try r.put("per_row_files", "skipped: --init-col");
        try r.putStruct("cfg", cfg);
        try r.put("model", cfg.modelName());
        try r.put("label", target);
        for (enc.classes, 0..) |c, i| {
            var key: [32]u8 = undefined;
            try r.put(try std.mem.print(&key, "class.{d}", .{i}), c);
        }
        try r.putf("folds", "{d}", .{n_folds});
        try r.putf("repeats", "{d}", .{repeats});
        try r.putf("fold_seed", "{d}", .{fold_seed});
        try r.putf("rows.scored", "{d}", .{n_scored});
        var sum: f64 = 0;
        for (pooled_buf.items, 0..) |v, i| {
            sum += v;
            var key: [32]u8 = undefined;
            try r.putf(try std.mem.print(&key, "score.oof.{d}", .{i}), "{d}", .{v});
        }
        const score = sum / @as(f64, @floatFromInt(pooled_buf.items.len));
        try r.putf("score.oof", "{d}", .{score});
        try r.finish(.{ .label = target, .model = cfg.modelName(), .metric = cfg.metricName(), .score = score, .sample = "out", .rows = full.n_rows });
        try out.print("record  {s}\n", .{r.path});
    }
    try out.flush();
}
