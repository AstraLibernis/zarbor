// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The quantised dataset and what defines it: the bin index type, bin policies and
//! parameters, `Dataset`, its row-major mirror and the weight and starting-score
//! readers. Its own file so `data.zig`, `schema.zig` and `bin_edges.zig` share it
//! without importing each other (rule 4); `data.zig` re-exports every name.

const std = @import("std");
const Pool = @import("zstrata").Pool;
const csv = @import("csv");
const ColumnKind = csv.ColumnKind;
const Frame = csv.Frame;

/// `u16` so categoricals can exceed 255 levels (ZIP3, city, metro). Measured at
/// parity with `u8` in the accumulation kernel (bound by the scattered histogram
/// update), so it costs memory only. See docs/archive/wide-categoricals.md.
pub const BinIdx = u16;

/// Hard ceiling from the index type; `n_bins` (`u16`) must hold it.
pub const max_bins = std.math.maxInt(BinIdx);

/// Strategy for choosing bin edges when quantising a numeric column with more
/// distinct values than the bin budget. With no more than that, every policy
/// gives one bin per value (bin_edges.zig `perValue`). Edges sit midway between
/// neighbouring training values except under `uniform`.
pub const BinPolicy = enum {
    /// Equal-count bins, XGBoost's rule: a cut landing on an already-cut value
    /// moves to the next one, so a heavy atom does not eat the budget.
    quantile,
    /// Equal-width bins between min and max. Cheapest; outliers waste bins.
    uniform,
    /// LightGBM's binning: `GreedyFindBin` with zero in a bin of its own and the
    /// budget split by sign. A value with a bin's worth of rows gets its own bin
    /// and the rest share the budget.
    greedy,
    /// CatBoost's default `GreedyLogSum`: repeatedly split the bin whose
    /// middle cut most raises the sum of log bin sizes, i.e. most evens them.
    logsum,
    /// Not a binning: `train`, `cv` and `tune` resolve it before binning by a quick 3-fold CV
    /// of each policy above (`cv.chooseBinPolicy`). `quantise` refuses it unresolved.
    auto,
};

/// The policies `auto` chooses between, in tie-break order.
pub const concrete_policies = [_]BinPolicy{ .quantile, .greedy, .logsum, .uniform };

/// How `quantise` turns columns into bins. Shared by every model.
pub const BinParams = struct {
    bin_policy: BinPolicy = .quantile,
    /// Rows a bin must hold before a cut, every policy (LightGBM's
    /// `min_data_in_bin`). Also caps the bin count at rows / this, so with a
    /// high `max_bin` the bins a column gets grow with the data.
    min_data_in_bin: u32 = 3,
    /// Bins per numeric feature, the missing bin included; at most 65,535 (`BinIdx`). A column
    /// that ends up with more than 256 bins is stored at two bytes per row in `wide_cols`, as wide
    /// categoricals are, and the rest stay at one byte; histogram work grows with the bin count
    /// (docs/measurements.md, wide bins).
    max_bin: u16 = 256,
    /// Categorical cardinality refused outright, so a free-text column cannot
    /// become an unaffordable histogram. Default 255 (the old `u8` limit) so
    /// widening `BinIdx` alone changes no existing run.
    max_cat_levels: u32 = 255,

    pub fn validate(p: BinParams) !void {
        if (p.max_bin < 2) return error.BadMaxBin;
    }
};

/// A quantised training matrix. Bin 0 is "missing", real values start at 1;
/// that lets split finding pick a default direction per split.
pub const Dataset = struct {
    gpa: std.mem.Allocator,
    n_rows: usize,
    n_features: usize,
    /// Column-major, one byte per bin: `bins[f * n_rows + r]`, read by partition
    /// one feature over scattered rows. Too-wide columns go to `wide_cols`.
    /// A partition slowdown once blamed on `u16` bins was `goesLeft` taking
    /// the whole `Split` by value (it now takes a `split.SplitTest`); the bin
    /// width "was never the cost" (docs/archive/wide-categoricals.md, "Three wrong guesses").
    bins: []u8,
    /// Column-major bins for features with more than 256 bins; empty otherwise.
    wide_cols: [][]BinIdx,
    /// Row-major copy: `bins_rm[r * n_features + f]`. Histogram building is
    /// faster on a contiguous row; partition would touch `n_features` times the
    /// cache lines here. Cost: `@sizeOf(BinIdx)` bytes per feature per row and
    /// one transpose at load. See docs/measurements.md (data.zig `bins_rm`).
    bins_rm: []BinIdx,
    /// Bins actually in use per feature, including the missing bin.
    n_bins: []u16,
    /// `edges[f][i]`: inclusive upper bound of real-value bin `i`; length `n_bins[f] - 2`.
    edges: [][]f32,
    /// `means[f][b]`: mean training value in bin `b` of numeric `f` (slot 0:
    /// column mean); empty for categoricals. Read only by the linear model:
    /// the edge midpoint is biased for skewed bins, the norm under quantile
    /// cuts on heavy tails. Trees compare bin indices only.
    means: [][]f32,
    kinds: []ColumnKind,
    names: [][]u8,
    /// Categorical level strings by dictionary id; empty for numeric. A bin
    /// *is* its first-appearance id, so without these a second file cannot be
    /// binned the same way and a saved model cannot score new data.
    levels: [][][]u8,
    /// Empty when the frame carried no target column.
    labels: []f32,
    /// Per-row weights (`--weight-col`); empty means every row weighs 1.
    weights: []f32 = &.{},
    /// Per-row starting raw scores (`--init-col`), row-major with one per model output
    /// (`init[r * width + c]`); empty means the model's own base score. A boosted model starts
    /// training from them and adds them back whenever it predicts rows that carry them.
    init: []f32 = &.{},

    pub fn deinit(d: *Dataset) void {
        const gpa = d.gpa;
        gpa.free(d.bins);
        for (d.wide_cols) |c| if (c.len != 0) gpa.free(c);
        gpa.free(d.wide_cols);
        gpa.free(d.bins_rm);
        gpa.free(d.n_bins);
        for (d.edges) |e| gpa.free(e);
        gpa.free(d.edges);
        for (d.means) |m| if (m.len != 0) gpa.free(m);
        gpa.free(d.means);
        gpa.free(d.kinds);
        for (d.names) |n| gpa.free(n);
        gpa.free(d.names);
        for (d.levels) |ls| {
            for (ls) |l| gpa.free(l);
            gpa.free(ls);
        }
        gpa.free(d.levels);
        if (d.labels.len != 0) gpa.free(d.labels);
        if (d.weights.len != 0) gpa.free(d.weights);
        if (d.init.len != 0) gpa.free(d.init);
        d.* = undefined;
    }

    /// `--extra-weight=W`: rows from `first` on weigh W, times any weight they have; earlier rows
    /// keep theirs. W = 1 changes nothing and leaves an unweighted dataset unweighted.
    pub fn weighRowsFrom(d: *Dataset, first: usize, w: f32) !void {
        if (!(w >= 0 and w < std.math.inf(f32))) return error.BadExtraWeight;
        if (w == 1 or first >= d.n_rows) return;
        if (d.weights.len == 0) {
            d.weights = try d.gpa.alloc(f32, d.n_rows);
            @memset(d.weights, 1);
        }
        for (d.weights[first..]) |*x| x.* *= w;
    }

    /// True when feature `f`'s bins do not fit in a byte.
    pub inline fn isWide(d: *const Dataset, f: usize) bool {
        return d.wide_cols[f].len != 0;
    }

    /// Asserts, not optional: callers dispatch on `isWide` first, and a
    /// silent wrong answer is a mis-partitioned tree.
    pub inline fn columnNarrow(d: *const Dataset, f: usize) []const u8 {
        std.debug.assert(!d.isWide(f));
        return d.bins[f * d.n_rows ..][0..d.n_rows];
    }

    pub inline fn columnWide(d: *const Dataset, f: usize) []const BinIdx {
        return d.wide_cols[f];
    }

    /// Feature `f` of row `r` becomes `src`'s feature `f` of row `order[r]`, in every layout;
    /// the other features are untouched. `src` has `d`'s shape (a `subset` of every row of it,
    /// or the reverse). Permutation importance shuffles one column with it, and restores it
    /// with `order` = 0, 1, 2, ...
    pub fn copyFeatureFrom(d: *Dataset, f: usize, src: *const Dataset, order: []const u32) void {
        std.debug.assert(order.len == d.n_rows and src.n_features == d.n_features and d.isWide(f) == src.isWide(f));
        const nf = d.n_features;
        if (d.isWide(f)) {
            for (d.wide_cols[f], order) |*x, r| x.* = src.wide_cols[f][r];
        } else {
            const s = src.columnNarrow(f);
            for (d.bins[f * d.n_rows ..][0..d.n_rows], order) |*x, r| x.* = s[r];
        }
        for (order, 0..) |r, i| d.bins_rm[i * nf + f] = src.bins_rm[@as(usize, r) * nf + f];
    }

    /// Largest bin count across features; sizes the histogram allocation.
    pub fn maxBins(d: *const Dataset) u16 {
        var m: u16 = 0;
        for (d.n_bins) |b| m = @max(m, b);
        return m;
    }
};

/// Fills the row-major mirror. Parallel over row blocks: sequential column
/// reads, one contiguous write run; by-feature would scatter every write.
const TransposeCtx = struct {
    bins: []const BinIdx,
    out: []BinIdx,
    n_rows: usize,
    n_features: usize,

    fn run(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
        _ = worker;
        const self: *TransposeCtx = @ptrCast(@alignCast(ctx));
        const nf = self.n_features;
        for (0..nf) |f| {
            const col = self.bins[f * self.n_rows ..][0..self.n_rows];
            var r = begin;
            while (r < end) : (r += 1) self.out[r * nf + f] = col[r];
        }
    }
};

/// Split the `BinIdx` scratch into the byte matrix partition reads plus
/// per-feature wide columns. The only place that knows which are wide.
pub fn splitByWidth(
    gpa: std.mem.Allocator,
    scratch: []const BinIdx,
    n_bins: []const u16,
    n_rows: usize,
    n_features: usize,
) !struct { narrow: []u8, wide: [][]BinIdx } {
    const narrow = try gpa.alloc(u8, n_features * n_rows);
    errdefer gpa.free(narrow);
    const wide = try gpa.alloc([]BinIdx, n_features);
    errdefer gpa.free(wide);
    @memset(wide, &.{});
    var made: usize = 0;
    errdefer for (wide[0..made]) |c| if (c.len != 0) gpa.free(c);

    while (made < n_features) : (made += 1) {
        const src = scratch[made * n_rows ..][0..n_rows];
        if (n_bins[made] <= 256) {
            const dst = narrow[made * n_rows ..][0..n_rows];
            for (src, dst) |v, *d| d.* = @intCast(v);
        } else {
            wide[made] = try gpa.dupe(BinIdx, src);
            @memset(narrow[made * n_rows ..][0..n_rows], 0);
        }
    }
    return .{ .narrow = narrow, .wide = wide };
}

pub fn buildRowMajor(
    gpa: std.mem.Allocator,
    pool: *Pool,
    bins: []const BinIdx,
    n_rows: usize,
    n_features: usize,
) ![]BinIdx {
    const out = try gpa.alloc(BinIdx, n_rows * n_features);
    errdefer gpa.free(out);
    var ctx = TransposeCtx{ .bins = bins, .out = out, .n_rows = n_rows, .n_features = n_features };
    pool.parallelFor(n_rows, &ctx, TransposeCtx.run, 4096);
    return out;
}

/// Starting-score columns, interleaved row-major (`[r * cols.len + c]`). Numeric and finite: a
/// missing starting score has no neutral value to stand in for it.
pub fn readInit(gpa: std.mem.Allocator, src: *const Frame, cols: []const usize) ![]f32 {
    const k = cols.len;
    const out = try gpa.alloc(f32, src.n_rows * k);
    errdefer gpa.free(out);
    for (cols, 0..) |col, c| {
        if (src.kinds[col] != .numeric) return error.InitColumnNotNumeric;
        for (src.values[col], 0..) |v, r| {
            if (!std.math.isFinite(v)) return error.MissingInitScore;
            out[r * k + c] = v;
        }
    }
    return out;
}

/// A weight column: numeric, every value finite and at least 0, and not all 0. A missing or
/// negative weight has no meaning a model could act on, so it is refused, not read as 0.
pub fn readWeights(gpa: std.mem.Allocator, src: *const Frame, col: usize) ![]f32 {
    if (src.kinds[col] != .numeric) return error.WeightColumnNotNumeric;
    const w = try gpa.dupe(f32, src.values[col]);
    errdefer gpa.free(w);
    var sum: f64 = 0;
    for (w) |v| {
        if (!std.math.isFinite(v)) return error.MissingWeight;
        if (v < 0) return error.NegativeWeight;
        sum += v;
    }
    if (sum <= 0) return error.WeightsSumToZero;
    return w;
}
