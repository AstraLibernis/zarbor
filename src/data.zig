// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Quantisation, plus re-exports of the CSV, dataset, schema and binning modules (CSV
//! ingest itself lives in `csv.zig`). Every column becomes bin indices up front
//! so the design stays in cache: bins are smaller than the f32 values. Split
//! finding uses bins; raw values only report thresholds.

const std = @import("std");
const Pool = @import("zstrata").Pool;

const dataset = @import("dataset.zig");
pub const BinIdx = dataset.BinIdx;
pub const max_bins = dataset.max_bins;
pub const BinPolicy = dataset.BinPolicy;
pub const concrete_policies = dataset.concrete_policies;
pub const BinParams = dataset.BinParams;
pub const Dataset = dataset.Dataset;
pub const splitByWidth = dataset.splitByWidth;
pub const buildRowMajor = dataset.buildRowMajor;
pub const readInit = dataset.readInit;
pub const readWeights = dataset.readWeights;

pub const csv = @import("csv");

/// Re-exported from `csv.zig`, `label_encoder.zig`, `schema.zig`,
/// `bin_edges.zig` (and `dataset.zig` above) so call sites did not move when the code did.
pub const ColumnKind = csv.ColumnKind;
pub const Frame = csv.Frame;
pub const readCsv = csv.readCsv;
pub const checkShape = csv.checkShape;

const label_encoder = @import("label_encoder.zig");
pub const LabelEncoder = label_encoder.LabelEncoder;
pub const LabelSpec = label_encoder.LabelSpec;
const schema = @import("schema.zig");
pub const Schema = schema.Schema;
pub const applySchema = schema.applySchema;
pub const explainWidth = schema.explainWidth;
const bin_edges = @import("bin_edges.zig");
pub const BinCtx = bin_edges.BinCtx;
pub const binMidpoint = bin_edges.binMidpoint;
pub const lowerBound = bin_edges.lowerBound;

// ------------------------------------------------------------------ binning

/// Quantise `src`. `label` names and encodes the target (excluded from
/// features); `skip` names columns to drop, e.g. an id.
pub fn quantise(
    gpa: std.mem.Allocator,
    pool: *Pool,
    src: *const Frame,
    cfg: BinParams,
    label: ?LabelSpec,
    skip: []const []const u8,
) !Dataset {
    if (cfg.bin_policy == .auto) return error.BinPolicyNotResolved;
    var feats: std.ArrayList(usize) = .empty;
    defer feats.deinit(gpa);
    outer: for (0..src.names.len) |c| {
        if (label) |ls| if (c == ls.col) continue;
        for (skip) |s| if (std.mem.eql(u8, src.names[c], s)) continue :outer;
        try feats.append(gpa, c);
    }
    const n_features = feats.items.len;
    if (n_features == 0) return error.NoFeatures;

    // Checked here, after `skip`: parallel binning collapses errors into
    // `BinningFailed` and cannot name the column.
    for (feats.items) |c| {
        if (src.kinds[c] == .categorical and src.levels[c].len > cfg.max_cat_levels)
            return error.CategoricalTooWide;
    }

    // Mutable, errdefer keyed on length: freed midway, then cleared so a
    // later failure does not double free.
    var bins = try gpa.alloc(BinIdx, n_features * src.n_rows);
    errdefer if (bins.len != 0) gpa.free(bins);
    const n_bins = try gpa.alloc(u16, n_features);
    errdefer gpa.free(n_bins);
    const edges = try gpa.alloc([]f32, n_features);
    errdefer gpa.free(edges);
    @memset(edges, &.{});
    // Free inner slices too: on `BinningFailed` other workers have allocated.
    errdefer for (edges) |e| if (e.len != 0) gpa.free(e);
    const means = try gpa.alloc([]f32, n_features);
    errdefer gpa.free(means);
    @memset(means, &.{});
    errdefer for (means) |m| if (m.len != 0) gpa.free(m);
    const kinds = try gpa.alloc(ColumnKind, n_features);
    errdefer gpa.free(kinds);
    const names = try gpa.alloc([]u8, n_features);
    errdefer gpa.free(names);
    var named: usize = 0;
    errdefer for (names[0..named]) |n| gpa.free(n);
    while (named < n_features) : (named += 1) {
        names[named] = try gpa.dupe(u8, src.names[feats.items[named]]);
        kinds[named] = src.kinds[feats.items[named]];
    }

    var ctx = BinCtx{
        .gpa = gpa,
        .src = src,
        .feature_cols = feats.items,
        .bins = bins,
        .n_bins = n_bins,
        .edges = edges,
        .means = means,
        .n_rows = src.n_rows,
        .max_cat_levels = cfg.max_cat_levels,
        .min_data_in_bin = cfg.min_data_in_bin,
        .max_bin = cfg.max_bin,
        .policy = cfg.bin_policy,
        .failed = .init(false),
    };
    // One feature per item: independent sort + linear pass, balances well.
    pool.parallelFor(n_features, &ctx, BinCtx.run, 1);
    if (ctx.failed.load(.monotonic)) return error.BinningFailed;

    const levels = try gpa.alloc([][]u8, n_features);
    errdefer gpa.free(levels);
    @memset(levels, &.{});
    errdefer for (levels) |ls| {
        for (ls) |l| if (l.len != 0) gpa.free(l);
        if (ls.len != 0) gpa.free(ls);
    };
    for (0..n_features) |f| {
        const col = feats.items[f];
        if (kinds[f] != .categorical) continue;
        const src_levels = src.levels[col];
        const copy = try gpa.alloc([]u8, src_levels.len);
        // Emptied before the fallible dupes so the errdefer walks valid slices.
        @memset(copy, &.{});
        levels[f] = copy;
        for (src_levels, copy) |from, *to| to.* = try gpa.dupe(u8, from);
    }

    const bins_rm = try buildRowMajor(gpa, pool, bins, src.n_rows, n_features);
    errdefer gpa.free(bins_rm);

    const split = try splitByWidth(gpa, bins, n_bins, src.n_rows, n_features);
    errdefer {
        gpa.free(split.narrow);
        for (split.wide) |c| if (c.len != 0) gpa.free(c);
        gpa.free(split.wide);
    }
    gpa.free(bins);
    bins = &.{};

    var labels: []f32 = &.{};
    errdefer if (labels.len != 0) gpa.free(labels);
    if (label) |ls| labels = try ls.enc.encode(gpa, src, ls.col);
    var weights: []f32 = &.{};
    errdefer if (weights.len != 0) gpa.free(weights);
    if (label) |ls| if (ls.weight_col) |wc| {
        weights = try readWeights(gpa, src, wc);
    };
    var init: []f32 = &.{};
    errdefer if (init.len != 0) gpa.free(init);
    if (label) |ls| if (ls.init_cols.len != 0) {
        init = try readInit(gpa, src, ls.init_cols);
    };

    return .{
        .gpa = gpa,
        .n_rows = src.n_rows,
        .n_features = n_features,
        .bins = split.narrow,
        .wide_cols = split.wide,
        .bins_rm = bins_rm,
        .n_bins = n_bins,
        .edges = edges,
        .means = means,
        .kinds = kinds,
        .names = names,
        .levels = levels,
        .labels = labels,
        .weights = weights,
        .init = init,
    };
}
/// splits: a threshold must mean the same on both halves.
pub fn subset(gpa: std.mem.Allocator, ds: *const Dataset, rows: []const u32) !Dataset {
    const n = rows.len;
    const bins = try gpa.alloc(u8, ds.n_features * n);
    errdefer gpa.free(bins);
    const wide = try gpa.alloc([]BinIdx, ds.n_features);
    errdefer gpa.free(wide);
    @memset(wide, &.{});
    var wmade: usize = 0;
    errdefer for (wide[0..wmade]) |c| if (c.len != 0) gpa.free(c);
    while (wmade < ds.n_features) : (wmade += 1) {
        const f = wmade;
        const dst = bins[f * n ..][0..n];
        if (ds.isWide(f)) {
            const src = ds.columnWide(f);
            const w = try gpa.alloc(BinIdx, n);
            for (rows, w) |r, *d| d.* = src[r];
            wide[f] = w;
            @memset(dst, 0);
        } else {
            const src = ds.columnNarrow(f);
            for (rows, dst) |r, *d| d.* = src[r];
        }
    }

    // No transpose: each source row is contiguous, so short memcpys.
    const nf = ds.n_features;
    const bins_rm = try gpa.alloc(BinIdx, nf * n);
    errdefer gpa.free(bins_rm);
    for (rows, 0..) |r, i| @memcpy(bins_rm[i * nf ..][0..nf], ds.bins_rm[@as(usize, r) * nf ..][0..nf]);

    const n_bins = try gpa.dupe(u16, ds.n_bins);
    errdefer gpa.free(n_bins);
    const kinds = try gpa.dupe(ColumnKind, ds.kinds);
    errdefer gpa.free(kinds);

    const edges = try gpa.alloc([]f32, ds.edges.len);
    errdefer gpa.free(edges);
    @memset(edges, &.{});
    var e: usize = 0;
    errdefer for (edges[0..e]) |x| gpa.free(x);
    while (e < ds.edges.len) : (e += 1) edges[e] = try gpa.dupe(f32, ds.edges[e]);

    const means = try gpa.alloc([]f32, ds.means.len);
    errdefer gpa.free(means);
    @memset(means, &.{});
    var mn: usize = 0;
    errdefer for (means[0..mn]) |x| if (x.len != 0) gpa.free(x);
    while (mn < ds.means.len) : (mn += 1) means[mn] = try gpa.dupe(f32, ds.means[mn]);

    const names = try gpa.alloc([]u8, ds.names.len);
    errdefer gpa.free(names);
    var nm: usize = 0;
    errdefer for (names[0..nm]) |x| gpa.free(x);
    while (nm < ds.names.len) : (nm += 1) names[nm] = try gpa.dupe(u8, ds.names[nm]);

    const levels = try gpa.alloc([][]u8, ds.levels.len);
    errdefer gpa.free(levels);
    @memset(levels, &.{});
    var lv: usize = 0;
    errdefer for (levels[0..lv]) |ls| {
        for (ls) |l| gpa.free(l);
        gpa.free(ls);
    };
    while (lv < ds.levels.len) : (lv += 1) {
        if (ds.levels[lv].len == 0) continue;
        const copy = try gpa.alloc([]u8, ds.levels[lv].len);
        for (ds.levels[lv], copy) |from, *to| to.* = try gpa.dupe(u8, from);
        levels[lv] = copy;
    }

    var labels: []f32 = &.{};
    if (ds.labels.len != 0) {
        labels = try gpa.alloc(f32, n);
        for (rows, labels) |r, *l| l.* = ds.labels[r];
    }
    errdefer if (labels.len != 0) gpa.free(labels);
    var weights: []f32 = &.{};
    if (ds.weights.len != 0) {
        weights = try gpa.alloc(f32, n);
        for (rows, weights) |r, *w| w.* = ds.weights[r];
    }
    errdefer if (weights.len != 0) gpa.free(weights);
    var init: []f32 = &.{};
    if (ds.init.len != 0) {
        const k = ds.init.len / ds.n_rows;
        init = try gpa.alloc(f32, n * k);
        for (rows, 0..) |r, i| @memcpy(init[i * k ..][0..k], ds.init[r * k ..][0..k]);
    }

    return .{
        .gpa = gpa,
        .n_rows = n,
        .n_features = ds.n_features,
        .bins = bins,
        .wide_cols = wide,
        .bins_rm = bins_rm,
        .n_bins = n_bins,
        .edges = edges,
        .means = means,
        .kinds = kinds,
        .names = names,
        .levels = levels,
        .labels = labels,
        .weights = weights,
        .init = init,
    };
}
