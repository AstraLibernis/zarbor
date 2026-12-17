// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The linear model's settings and its design matrix (bins to standardised columns).
//! Its own file so `linear.zig` and `lin_solve.zig` share it without importing each
//! other (rule 4); `linear.zig` re-exports every name.

const std = @import("std");
const data = @import("data.zig");
const Dataset = data.Dataset;
const Objective = @import("objective.zig").Objective;

/// How coefficients are fitted. Both minimise the *same* convex objective, so where
/// both arrive they must agree; measured, with the exceptions, in docs/archive/linear-solvers.md.
pub const LinSolver = enum {
    /// **L-BFGS** (limited-memory Broyden-Fletcher-Goldfarb-Shanno), **OWL-QN**
    /// (orthant-wise limited-memory quasi-Newton) when `alpha` > 0. Tens of passes where
    /// first-order needs thousands; scikit-learn LogisticRegression's default, so comparable.
    lbfgs,
    /// **Adam** (adaptive moment estimation), full batch, L1 proximal step. No objective
    /// evaluation, so no line search: cheaper passes, but far more of them.
    adam,
};

/// Linear model settings; `objective` picks logistic or linear regression (objective.zig).
pub const Params = struct {
    objective: Objective = .logistic,
    /// Multiplier on positive-class gradients; >1 upweights an imbalanced minority.
    scale_pos_weight: f32 = 1.0,
    /// Classes under `objective = softmax` (multinomial logistic regression); set from the
    /// label's classes, not by hand.
    num_class: u32 = 0,
    /// L2 penalty on the coefficients (ridge). The intercept is unpenalised.
    lambda: f32 = 1.0,
    /// L1 penalty on the coefficients (lasso). The intercept is unpenalised.
    alpha: f32 = 0.0,
    /// Which optimiser fits the coefficients. Linear only.
    lin_solver: LinSolver = .lbfgs,
    /// Max full-batch iterations. `lbfgs` usually stops on `lin_tol` within a few
    /// dozen; `adam` usually needs all. Linear only.
    lin_epochs: u32 = 300,
    /// Adam step size; `lbfgs` ignores it (line search sets its step). Linear only.
    lin_lr: f32 = 0.05,
    /// Stop when an iteration's largest coefficient change is below this (both solvers).
    lin_tol: f32 = 1e-7,
    /// Standardise columns to zero mean, unit variance. Off (scale-dependent penalties) is rarely right.
    lin_standardize: bool = true,
    /// Log solver progress (objective and gradient norm; `adam` logs the largest
    /// coefficient step instead of the objective) every N iterations for `lbfgs`,
    /// every 10*N epochs for `adam`, plus the last. 0 silences training.
    verbose_eval: u32 = 10,

    pub fn validate(p: Params) !void {
        if (p.lin_epochs == 0) return error.NoEpochs;
        if (p.lin_lr <= 0) return error.BadLinearLr;
        if (p.lambda < 0 or p.alpha < 0) return error.NegativeRegularisation;
        if (p.objective == .softmax) {
            if (p.num_class < 2) return error.SoftmaxNeedsClasses;
            if (p.scale_pos_weight != 1) return error.ScalePosWeightNeedsBinary;
        }
    }
};

/// One-hot ceiling: fail loudly rather than silently build a huge design matrix.
pub const max_design_cols: usize = 1 << 16;

pub const numeric_col: u16 = std.math.maxInt(u16);

/// One design-matrix column; public because saving a linear model writes these.
pub const Col = struct {
    feature: u32,
    /// `numeric_col`, or the bin this one-hot column indicates.
    bin: u16,
    center: f32,
    /// 1/stddev; 0 for a constant column, zeroing it rather than dividing by ~0.
    scale: f32,
};

/// Bin-to-value tables plus the standardisation the fit was done under.
/// Owned by the model because prediction needs exactly the same mapping.
pub const Design = struct {
    gpa: std.mem.Allocator,
    cols: []Col,
    /// `repr[f][b]`: the value bin `b` of feature `f` stands for. Numeric only.
    repr: [][]f32,

    pub fn deinit(d: *Design) void {
        for (d.repr) |r| if (r.len != 0) d.gpa.free(r);
        d.gpa.free(d.repr);
        d.gpa.free(d.cols);
        d.* = undefined;
    }

    pub inline fn raw(d: *const Design, c: Col, ds: *const Dataset, row: usize) f32 {
        // A column with more than 256 bins lives in `wide_cols`; its narrow slot is zeros.
        const b: data.BinIdx = if (ds.isWide(c.feature)) ds.columnWide(c.feature)[row] else ds.columnNarrow(c.feature)[row];
        if (c.bin == numeric_col) return d.repr[c.feature][b];
        return if (b == c.bin) 1.0 else 0.0;
    }

    pub inline fn value(d: *const Design, c: Col, ds: *const Dataset, row: usize) f32 {
        return (d.raw(c, ds, row) - c.center) * c.scale;
    }

    /// Per column, `value` for every bin of its feature, computed by the same f32 expression.
    /// The solver's loops index these instead of recomputing per row and re-checking each
    /// read for a wide column. Caller frees with `freeTables`.
    pub fn valueTables(d: *const Design, gpa: std.mem.Allocator, ds: *const Dataset) ![][]f32 {
        const t = try gpa.alloc([]f32, d.cols.len);
        var made: usize = 0;
        errdefer {
            for (t[0..made]) |x| gpa.free(x);
            gpa.free(t);
        }
        for (d.cols, t) |c, *tab| {
            tab.* = try gpa.alloc(f32, ds.n_bins[c.feature]);
            made += 1;
            for (tab.*, 0..) |*v, b| {
                const rv: f32 = if (c.bin == numeric_col) d.repr[c.feature][b] else if (b == c.bin) 1.0 else 0.0;
                v.* = (rv - c.center) * c.scale;
            }
        }
        return t;
    }

    pub fn freeTables(gpa: std.mem.Allocator, t: [][]f32) void {
        for (t) |x| gpa.free(x);
        gpa.free(t);
    }
};

pub fn buildDesign(
    gpa: std.mem.Allocator,
    ds: *const Dataset,
    standardize: bool,
) !Design {
    const repr = try gpa.alloc([]f32, ds.n_features);
    errdefer gpa.free(repr);
    @memset(repr, &.{});

    var cols: std.ArrayList(Col) = .empty;
    errdefer cols.deinit(gpa);

    for (0..ds.n_features) |f| {
        const nb = ds.n_bins[f];
        if (nb <= 1) continue; // nothing but the missing bin: no information
        switch (ds.kinds[f]) {
            .numeric => {
                const table = try gpa.alloc(f32, nb);
                repr[f] = table;
                // Binning's per-bin value means. Without `quantise`, fall back to edge
                // midpoints: biased under skew, and measurably less accurate.
                if (ds.means[f].len == nb) {
                    @memcpy(table, ds.means[f]);
                } else {
                    var sum: f64 = 0;
                    for (1..nb) |b| {
                        table[b] = data.binMidpoint(ds.edges[f], b - 1);
                        sum += table[b];
                    }
                    // Bin 0 (missing) gets the unweighted average of the bin midpoints.
                    // Standardisation centres on the row mean, so it is not zero after it.
                    table[0] = @floatCast(sum / @as(f64, @floatFromInt(nb - 1))); // nb >= 2: checked above
                }
                try cols.append(gpa, .{ .feature = @intCast(f), .bin = numeric_col, .center = 0, .scale = 1 });
            },
            .categorical => {
                if (cols.items.len + nb - 1 > max_design_cols) return error.DesignMatrixTooWide;
                for (1..nb) |b| {
                    try cols.append(gpa, .{
                        .feature = @intCast(f),
                        .bin = @intCast(b),
                        .center = 0,
                        .scale = 1,
                    });
                }
            },
        }
        if (cols.items.len > max_design_cols) return error.DesignMatrixTooWide;
    }

    if (cols.items.len == 0) return error.NoUsableFeatures;

    var d = Design{ .gpa = gpa, .cols = try cols.toOwnedSlice(gpa), .repr = repr };
    errdefer d.deinit();

    if (standardize) {
        const n: f64 = @floatFromInt(ds.n_rows);
        for (d.cols) |*c| {
            var sum: f64 = 0;
            var sq: f64 = 0;
            for (0..ds.n_rows) |r| {
                const v = d.raw(c.*, ds, r);
                sum += v;
                sq += @as(f64, v) * v;
            }
            const mean = sum / n;
            const varr = @max(sq / n - mean * mean, 0);
            const sd = @sqrt(varr);
            c.center = @floatCast(mean);
            c.scale = if (sd > 1e-12) @floatCast(1.0 / sd) else 0.0;
        }
    }
    return d;
}
