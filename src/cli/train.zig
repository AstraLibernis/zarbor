// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zarbor <train.csv>`: fit one model against one train/valid split.

const std = @import("std");
const builtin = @import("builtin");
const zarbor = @import("zarbor");
const args = @import("args.zig");
const config = zarbor.config;
const data = zarbor.data;
const pool_mod = zarbor.pool;
const linear = zarbor.linear;
const metric = zarbor.metric;
const prof = zarbor.prof;
const csv = zarbor.csv;
const csv_profile = zarbor.csv_profile;
const common = @import("common.zig");
const runrec = @import("runrec.zig");
const Fitted = zarbor.fitted.Fitted;
const explainLabel = common.explainLabel;
const usage = @import("main.zig").usage;

pub fn run(init: std.process.Init, gpa: std.mem.Allocator, out: *std.Io.Writer) !void {
    const io = init.io;

    var cfg: config.Config = .{};
    var csv_path: ?[]const u8 = null;
    var label: ?[]const u8 = null;
    var valid_frac: f32 = 0.2;
    var split_seed: u64 = 1;
    var max_bytes: usize = 1 << 31;
    var split_col: ?[]const u8 = null;
    var extra_path: ?[]const u8 = null;
    var extra_weight: f32 = 1;
    var weight_col: ?[]const u8 = null;
    var init_col: ?[]const u8 = null;
    var init_model: ?[]const u8 = null;
    var save_path: ?[]const u8 = null;
    var pos_label: ?[]const u8 = null;
    var rec_flags: runrec.Flags = .{};

    var drops: std.ArrayList([]const u8) = .empty;
    defer drops.deinit(gpa);

    // Which config fields the user named. Each algo fills in the rest with
    // defaults that suit it, and must not overwrite an explicit choice.
    var explicit: std.ArrayList([]const u8) = .empty;
    defer explicit.deinit(gpa);

    var it = args.Iterator.init(init.minimal.args, 0);
    while (it.next()) |arg| {
        const flag = switch (arg) {
            .positional => |p| {
                csv_path = p;
                continue;
            },
            .bare => |b| {
                if (try rec_flags.take(b, "")) continue;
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
        } else if (std.mem.eql(u8, key, "valid-frac")) {
            valid_frac = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, key, "split-seed")) {
            split_seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "save")) {
            save_path = val;
        } else if (std.mem.eql(u8, key, "profile")) {
            prof.enabled = std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "split-col")) {
            split_col = val;
        } else if (std.mem.eql(u8, key, "extra-train")) {
            extra_path = val;
        } else if (std.mem.eql(u8, key, "extra-weight")) {
            extra_weight = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, key, "weight-col")) {
            weight_col = val;
        } else if (std.mem.eql(u8, key, "init-col")) {
            init_col = val;
        } else if (std.mem.eql(u8, key, "init-model")) {
            init_model = val;
        } else if (std.mem.eql(u8, key, "max-bytes")) {
            max_bytes = try std.fmt.parseInt(usize, val, 10);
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
    // NaN fails both comparisons; 1 would leave no training rows.
    if (!(valid_frac >= 0 and valid_frac < 1)) return error.ValidFracOutOfRange;

    const pool = try pool_mod.Pool.init(gpa, cfg.n_threads);
    defer pool.deinit();

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();

    var frame = try data.readCsv(gpa, io, pool, path, max_bytes);
    var frame_live = true;
    defer if (frame_live) frame.deinit();
    try data.checkShape(&frame, out);
    const t_read = std.Io.Timestamp.now(io, .awake).toNanoseconds();

    {
        // Cheap enough to do unconditionally, and it is the line that catches
        // a file read wrong -- a column silently all-NaN, a categorical that
        // was meant to be numeric -- before a score is blamed on the model.
        const stats = try csv_profile.profile(gpa, &frame);
        defer gpa.free(stats);
        try csv_profile.writeSummary(out, &frame, stats);
    }

    const label_col = frame.columnIndex(target) orelse return error.LabelColumnNotFound;
    try common.checkDrops(out, &frame, drops.items);
    // The run record: begun before training, so a run that fails still says what it tried.
    var rec = try runrec.begin(gpa, io, init, rec_flags, "zarbor-train", 0, path, save_path);
    defer if (rec) |*r| r.deinit();
    var ids: runrec.Ids = if (rec != null) try .from(gpa, &frame, rec_flags.id_col) else .{ .gpa = gpa };
    defer ids.deinit();
    // `--extra-train`: rows appended after the file's own; they join the training side of the
    // split and are never validated on.
    var n_main = frame.n_rows;
    if (extra_path) |ep| {
        var may_lack: std.ArrayList([]const u8) = .empty;
        defer may_lack.deinit(gpa);
        try may_lack.appendSlice(gpa, drops.items);
        if (split_col) |sc| try may_lack.append(gpa, sc);
        n_main = try common.appendExtra(gpa, io, pool, out, &frame, ep, max_bytes, may_lack.items);
    }

    // An explicit split column assigns rows to train/validation by value
    // instead of by a random draw. It exists so an external tool can hand this
    // program exactly the same partition it used itself, which is the only way
    // to compare against another implementation without the split being a
    // confound. It is a label, never a feature.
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
    var split_idx: ?usize = null;
    if (split_col) |name| {
        split_idx = frame.columnIndex(name) orelse return error.SplitColumnNotFound;
        try drops.append(gpa, name);
    }

    // Fix the class order before anything reads the target. Left to the
    // dictionary, "1" would mean whichever class the first row happened to
    // hold, so the same data in a different row order would train the
    // opposite model.
    var enc = data.LabelEncoder.forObjective(gpa, &frame, label_col, pos_label, cfg.objective()) catch |err| {
        try explainLabel(out, err, target);
        return err;
    };
    defer enc.deinit();
    // Softmax: the label's classes are the model's, fixed before any fold or split can miss one.
    if (cfg.objective() == .softmax) cfg.setNumClass(@intCast(enc.classes.len));

    // --- train / validation split ---
    const perm = try gpa.alloc(u32, frame.n_rows);
    defer gpa.free(perm);

    var n_train: usize = undefined;
    var n_valid: usize = undefined;

    if (split_idx) |sc| {
        // Train rows first, validation rows after, so the same `subset` calls
        // below work unchanged. A value >= 0.5 means validation; below, or
        // NaN, means training.
        const col = frame.values[sc][0..n_main];
        var head: usize = 0;
        var tail: usize = n_main;
        for (col, 0..) |v, i| {
            if (v >= 0.5) {
                tail -= 1;
                perm[tail] = @intCast(i);
            } else {
                perm[head] = @intCast(i);
                head += 1;
            }
        }
        n_train = head;
        n_valid = n_main - head;
        if (n_train == 0) return error.SplitColumnLeftNoTrainingRows;
    } else {
        for (perm[0..n_main], 0..) |*p, i| p.* = @intCast(i);
        n_valid = @intFromFloat(@round(@as(f32, @floatFromInt(n_main)) * valid_frac));
        n_train = n_main - n_valid;
        // With nothing to hold out, the shuffle and the sort back to file order cancel out.
        if (n_valid != 0) {
            var prng: std.Random.DefaultPrng = .init(split_seed);
            const r = prng.random();
            var i: usize = n_main;
            while (i > 1) {
                i -= 1;
                const j = r.uintLessThan(usize, i + 1);
                std.mem.swap(u32, &perm[i], &perm[j]);
            }
        }
        // The shuffle picks which rows validate; each side then goes back to file order. Row order
        // is the time order that ordered target statistics read (`--cat_split=ctr`, CatBoost's
        // `has_time`), so a shuffled training set would change what each row may see.
        std.sort.pdq(u32, perm[0..n_train], {}, std.sort.asc(u32));
        std.sort.pdq(u32, perm[n_train..n_main], {}, std.sort.asc(u32));
    }
    // The extra rows go after the file's training rows, in their own order; validation moves up.
    if (n_main < frame.n_rows) {
        const n_extra = frame.n_rows - n_main;
        @memmove(perm[n_train + n_extra ..], perm[n_train..n_main]);
        for (perm[n_train..][0..n_extra], n_main..) |*p, i| p.* = @intCast(i);
        n_train += n_extra;
    }

    // `--init-model`: keep boosting a saved model. Its schema bins this file, so old and new trees
    // read the same bins; its raw scores become each row's starting score; the saved result is its
    // trees followed by the new ones.
    var prior: ?zarbor.model.Bundle = null;
    defer if (prior) |*p| p.deinit();
    if (init_model) |mp| {
        prior = try zarbor.model.load(gpa, io, mp);
        const p = &prior.?;
        if (p.kind != .gbdt or cfg.algo != .gbdt) return error.InitModelNeedsGbdt;
        if (p.objective != cfg.objective()) return error.InitModelObjectiveDiffers;
        if (p.width() != cfg.width()) return error.InitModelClassesDiffer;
        if (p.classes.len != enc.classes.len) return error.InitModelClassesDiffer;
        for (p.classes, enc.classes) |a, b| if (!std.mem.eql(u8, a, b)) return error.InitModelClassesDiffer;
    }

    // `--bin_policy=auto`: score each policy by CV on the training rows only, so the hold-out
    // score below stays a hold-out score.
    if (cfg.bin.bin_policy == .auto and prior == null) {
        var scores: [data.concrete_policies.len]zarbor.cv.PolicyScore = undefined;
        cfg.bin.bin_policy = try zarbor.cv.chooseBinPolicy(gpa, io, pool, &frame, cfg, .{ .col = label_col, .enc = &enc, .weight_col = weight_idx, .init_cols = init_idx.items }, drops.items, null, perm[0..n_train], &scores);
        try zarbor.cv.writePolicyScores(out, &scores, cfg.bin.bin_policy);
    }

    // `bin` times binning alone: the split above and any `auto` choice are not binning.
    const t_bin0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    const spec: data.LabelSpec = .{ .col = label_col, .enc = &enc, .weight_col = weight_idx, .init_cols = init_idx.items };
    var full = if (prior) |*p| data.applySchema(gpa, pool, &frame, &p.schema, spec) catch |err| {
        try explainLabel(out, err, target);
        return err;
    } else data.quantise(gpa, pool, &frame, cfg.bin, spec, drops.items) catch |err| {
        if (err == error.CategoricalTooWide) try data.explainWidth(out, &frame, cfg.bin, drops.items);
        try explainLabel(out, err, target);
        return err;
    };
    var full_live = true;
    defer if (full_live) full.deinit();
    if (prior) |*p| {
        // The saved model's raw scores (plus any `--init-col`) start every row.
        const raw = try gpa.alloc(f32, full.n_rows * p.width());
        p.predictRaw(pool, &full, raw);
        if (full.init.len != 0) gpa.free(full.init);
        full.init = raw;
        try out.print("init    continuing {s}: {d} trees\n", .{ init_model.?, p.trees.len });
    }
    if (extra_weight != 1 and extra_path == null) return error.ExtraWeightNeedsExtraTrain;
    try full.weighRowsFrom(n_main, extra_weight);
    enc.validate(full.labels, cfg.objective()) catch |err| {
        try explainLabel(out, err, target);
        return err;
    };
    const t_bin = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    cfg.applyForestFeatureDefault(full.n_features, explicit.items);

    try out.print(
        \\data    {s}
        \\rows    {d}
        \\feats   {d}  (label "{s}")
        \\model   {s}
        \\threads {d}
        \\build   {s}
        \\read    {d} ms
        \\bin     {d} ms
        \\
    , .{
        path,
        full.n_rows,
        full.n_features,
        target,
        cfg.modelName(),
        pool.workerCount(),
        // `zig build` defaults to Debug, and a Debug binary is many times
        // slower. Printing the mode means a benchmark can never quietly measure
        // the wrong build -- which is exactly what happened once.
        @tagName(builtin.mode),
        @divTrunc(t_read - t0, 1_000_000),
        @divTrunc(t_bin - t_bin0, 1_000_000),
    });
    // Print the encoding rather than leaving it implicit: which class is 1
    // decides the sign of every prediction, and it is the one thing a reader
    // cannot check from the numbers alone.
    try printEncoding(out, &enc);
    try out.flush();

    var train_ds = try data.subset(gpa, &full, perm[0..n_train]);
    defer train_ds.deinit();

    var valid_ds: ?data.Dataset = null;
    if (n_valid != 0) valid_ds = try data.subset(gpa, &full, perm[n_train..]);
    defer if (valid_ds) |*v| v.deinit();

    // The split owns copies of everything it needs, and a save needs only the schema, so the
    // CSV frame and the full matrix are dead from here: freed now, not at exit, they would
    // otherwise sit in the fit's peak memory.
    var schema: ?data.Schema = if (save_path != null) try data.Schema.fromDataset(gpa, &full) else null;
    defer if (schema) |*sch| sch.deinit();
    var rec_schema: ?data.Schema = if (rec != null) try data.Schema.fromDataset(gpa, &full) else null;
    defer if (rec_schema) |*sch| sch.deinit();
    full.deinit();
    full_live = false;
    frame.deinit();
    frame_live = false;

    try out.print("train   {d} rows / valid {d} rows\n\n", .{ n_train, n_valid });
    try out.flush();

    const t_train0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    const valid_ptr: ?*const data.Dataset = if (valid_ds) |*v| v else null;

    try cfg.validate();
    var res = try Fitted.train(gpa, pool, &train_ds, valid_ptr, cfg, out);
    defer res.model.deinit();
    try printTiming(out, io, t_train0, res.model.stepName(), res.steps, res.valid_ns);
    if (res.lin_fit) |fit| try reportLinearFit(out, cfg.linear, &res.model.linear, fit);
    if (save_path) |sp| {
        const sch = schema.?;
        schema = null; // `save` owns it now
        if (prior) |*p| {
            // One model: the saved one's base and trees, then the new trees.
            var b = try zarbor.model.fromBooster(gpa, &res.model.gbdt, sch);
            defer b.deinit();
            const old = try zarbor.model.dupeTrees(gpa, p.trees);
            defer gpa.free(old);
            const all = try gpa.alloc(zarbor.tree.Tree, old.len + b.trees.len);
            @memcpy(all[0..old.len], old);
            @memcpy(all[old.len..], b.trees);
            gpa.free(b.trees);
            b.trees = all;
            b.base_score = p.base_score;
            @memcpy(b.class_base, p.class_base);
            try b.setLabel(target, &enc);
            try zarbor.model.save(gpa, io, sp, &b);
        } else try res.model.save(gpa, io, sp, sch, target, &enc);
        try out.print("saved   {s}\n", .{sp});
    }
    if (valid_ds) |*v| {
        const scores = try gpa.alloc(f32, v.n_rows * cfg.width());
        defer gpa.free(scores);
        switch (cfg.objective()) {
            .absolute_error, .quantile, .pseudo_huber, .poisson => {
                // The loss's own metric on natural-scale predictions, as cv scores it.
                res.model.predict(pool, v, scores);
                try out.print("valid   {s}={d:.6}  rmse={d:.6}{s}\n", .{
                    cfg.metricName(),
                    try zarbor.cv.holdoutScore(gpa, cfg, scores, v.labels, v.weights),
                    if (v.weights.len != 0) metric.rmseW(scores, v.labels, v.weights) else metric.rmse(scores, v.labels),
                    if (v.weights.len != 0) "  (weighted)" else "",
                });
            },
            else => {
                const scale = res.model.predictForReport(pool, v, scores);
                try report(gpa, out, cfg.objective(), scores, v.labels, scale, cfg.width(), v.weights);
                // A chosen metric the fixed report does not show.
                if (cfg.eval_metric) |m| try out.print("valid   {s}={d:.6}{s}\n", .{
                    @tagName(m),
                    try metric.evaluate(gpa, m, .{ .objective = cfg.objective(), .k = cfg.width() }, scores, scale, v.labels, v.weights),
                    if (v.weights.len != 0) "  (weighted)" else "",
                });
            },
        }
    }
    if (rec) |*r| {
        try r.putStruct("cfg", cfg);
        try r.put("model", cfg.modelName());
        try r.put("label", target);
        for (enc.classes, 0..) |c, i| {
            var key: [32]u8 = undefined;
            try r.put(try std.mem.print(&key, "class.{d}", .{i}), c);
        }
        try r.putf("rows.train", "{d}", .{n_train});
        try r.putf("rows.valid", "{d}", .{n_valid});
        try r.putf("steps", "{d}", .{res.steps});
        var score: ?f64 = null;
        if (valid_ds) |*v| {
            if (prior != null or init_idx.items.len != 0) {
                // The record's model would be only the new trees, without the starting scores.
                try r.put("per_row_files", "skipped: --init-model / --init-col");
            } else {
                var b = try res.model.toBundle(gpa, rec_schema.?);
                rec_schema = null; // the bundle owns it now
                defer Fitted.releaseBundle(&b);
                var col = try runrec.Collector.init(gpa, r, pool, rec_flags, cfg, b.schema.names);
                defer col.deinit();
                try col.add(&b, v, perm[n_train..], 0, &ids);
                try col.finish();
                const p = try gpa.alloc(f32, v.n_rows * cfg.width());
                defer gpa.free(p);
                res.model.predict(pool, v, p);
                score = try zarbor.cv.holdoutScore(gpa, cfg, p, v.labels, v.weights);
            }
        }
        if (score) |s| try r.putf("score.valid", "{d}", .{s});
        try r.finish(.{ .label = target, .model = cfg.modelName(), .metric = cfg.metricName(), .score = score, .sample = "out", .rows = n_train + n_valid });
        try out.print("record  {s}\n", .{r.path});
    }
    try prof.report(out);
    try out.flush();
}

/// `valid_ns` is time spent predicting and scoring the validation set. It is
/// reported separately rather than folded in, because it is not part of
/// fitting: a benchmark against a library called with no eval set would
/// otherwise charge us for work that library never did.
fn printTiming(
    out: *std.Io.Writer,
    io: std.Io,
    t0: i128,
    unit: []const u8,
    n: u32,
    valid_ns: u64,
) !void {
    const ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, 1_000_000);
    const vms = valid_ns / 1_000_000;
    const fit: i128 = ms - @as(i128, @intCast(vms));
    try out.print(
        \\
        \\rounds  {d}
        \\train   {d} ms  ({d:.2} ms/{s})
        \\
    , .{
        n,
        ms,
        @as(f64, @floatFromInt(ms)) / @as(f64, @floatFromInt(@max(n, 1))),
        unit,
    });
    if (vms != 0) try out.print("fit     {d} ms  (+{d} ms validating)\n", .{ fit, vms });
}

const Scale = zarbor.fitted.Scale;

fn report(
    gpa: std.mem.Allocator,
    out: *std.Io.Writer,
    obj: zarbor.objective.Objective,
    pred: []const f32,
    labels: []const f32,
    scale: Scale,
    width: usize,
    weights: []const f32,
) !void {
    if (weights.len != 0) {
        // Weighted holdout: the same metrics, each row counted by its weight.
        switch (obj) {
            .logistic => try out.print("valid   auc={d:.6}  logloss={d:.6}  (weighted)\n", .{
                try metric.aucW(gpa, pred, labels, weights),
                switch (scale) {
                    .raw => metric.loglossW(pred, labels, weights),
                    .natural => metric.loglossProbW(pred, labels, weights),
                },
            }),
            .squared_error => try out.print("valid   rmse={d:.6}  (weighted)\n", .{metric.rmseW(pred, labels, weights)}),
            .softmax => try out.print("valid   mlogloss={d:.6}  accuracy={d:.6}  (weighted)\n", .{
                switch (scale) {
                    .raw => metric.mloglossW(pred, labels, width, weights),
                    .natural => metric.mloglossProbW(pred, labels, width, weights),
                },
                metric.accuracyW(pred, labels, width, weights),
            }),
            else => unreachable, // the regression losses report at the call site
        }
        return;
    }
    switch (obj) {
        .logistic => {
            const a = try metric.auc(gpa, pred, labels);
            const ll = switch (scale) {
                .raw => metric.logloss(pred, labels),
                .natural => metric.loglossProb(pred, labels),
            };
            try out.print("valid   auc={d:.6}  logloss={d:.6}\n", .{ a, ll });
        },
        .squared_error => {
            try out.print("valid   rmse={d:.6}\n", .{metric.rmse(pred, labels)});
        },
        .softmax => {
            const ll = switch (scale) {
                .raw => metric.mlogloss(pred, labels, width),
                .natural => metric.mloglossProb(pred, labels, width),
            };
            try out.print("valid   mlogloss={d:.6}  accuracy={d:.6}\n", .{ ll, metric.accuracy(pred, labels, width) });
        },
        else => unreachable, // the regression losses report at the call site
    }
}

/// Show which class became which number, or that the target was already
/// numeric and untouched.
fn printEncoding(out: *std.Io.Writer, enc: *const data.LabelEncoder) !void {
    if (enc.classes.len == 0) {
        try out.writeAll("encode  numeric target, used as-is\n");
        return;
    }
    try out.writeAll("encode  ");
    for (enc.classes, 0..) |c, i| {
        if (i != 0) try out.writeAll("  ");
        try out.print("\"{s}\"={d}", .{ c, i });
    }
    try out.writeAll("\n");
}

/// The linear model's coefficient count, and whether its solver converged:
/// a stall prints why and what to try.
fn reportLinearFit(out: *std.Io.Writer, p: linear.Params, m: *const linear.Linear, fit: linear.Fit) !void {
    try out.print("coefs   {d} ({d} zero)\n", .{ m.w.len, m.nZero() });
    if (fit.stalled()) {
        // Silence here used to mean "fitted". It did not: with
        // `--lin_standardize=false` on a column with large values,
        // the coefficient steps can fall under `lin_tol` within a few
        // iterations while the gradient is still enormous, and the
        // result ranks by that one column and nothing else.
        try out.print(
            \\STALLED the solver stopped moving while the gradient was still
            \\        large ({e:.2}, from {e:.2} at the start). These
            \\        coefficients are not a fitted model.
            \\
        , .{ fit.g_last, fit.g_first });
        if (!p.lin_standardize)
            try out.writeAll(
                \\        The usual cause is unscaled columns. Try
                \\        --lin_standardize=true.
                \\
            );
        // Adam has no line search, so it cannot report "could not
        // move"; it just runs out of schedule. A gradient still
        // this large after the budget is as likely to mean the
        // budget was short as that the problem is ill-scaled.
        if (p.lin_solver == .adam)
            try out.writeAll(
                \\        adam needs far more epochs than lbfgs. Try
                \\        --lin_epochs=30000, or --lin_solver=lbfgs.
                \\
            );
    } else {
        try out.print("fit     converged, |g|max {e:.2} from {e:.2}\n", .{
            fit.g_last, fit.g_first,
        });
    }
}
