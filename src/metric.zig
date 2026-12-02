// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Evaluation metrics.

const std = @import("std");
const base_metric = @import("metric");
const Objective = @import("objective.zig").Objective;

/// What a holdout is scored by: early stopping, the logged validation score, `cv` and `tune`.
/// Names follow XGBoost's `eval_metric` where it has one. Each objective has a default
/// (`defaultFor`); `--eval_metric` picks another that fits the target (`fits`).
pub const Metric = enum {
    /// ROC AUC (binary).
    auc,
    /// Average precision, the area under the precision-recall curve as scikit-learn's
    /// `average_precision_score` takes it (binary).
    aucpr,
    /// Binary cross-entropy.
    logloss,
    /// Share of rows on the wrong side of probability 0.5 (XGBoost's `error`; binary).
    error_rate,
    /// Share of rows whose most likely class is their class (binary or multiclass).
    accuracy,
    /// Multiclass cross-entropy.
    mlogloss,
    rmse,
    mae,
    /// Coefficient of determination, `1 - SS_res / SS_tot` (scikit-learn's `r2_score`).
    r2,
    /// Mean pinball loss at `quantile_alpha`.
    pinball,
    /// Mean pseudo-Huber error at `huber_slope`.
    mphe,
    /// Mean Poisson negative log-likelihood (predictions must be positive: `poisson` only).
    poisson_nloglik,

    pub fn defaultFor(obj: Objective) Metric {
        return switch (obj) {
            .logistic => .auc,
            .squared_error => .rmse,
            .softmax => .mlogloss,
            .absolute_error => .mae,
            .quantile => .pinball,
            .pseudo_huber => .mphe,
            .poisson => .poisson_nloglik,
        };
    }

    pub fn higherIsBetter(m: Metric) bool {
        return switch (m) {
            .auc, .aucpr, .accuracy, .r2 => true,
            else => false,
        };
    }

    /// Whether `m` can score predictions of `obj`.
    pub fn fits(m: Metric, obj: Objective) bool {
        return switch (m) {
            .auc, .aucpr, .logloss, .error_rate => obj == .logistic,
            .accuracy => obj == .logistic or obj == .softmax,
            .mlogloss => obj == .softmax,
            .rmse, .mae, .r2, .pinball, .mphe => !obj.classifies(),
            .poisson_nloglik => obj == .poisson,
        };
    }
};

/// Whether scores are the model's raw output (log-odds, class scores, log mean) or its
/// predictions (probabilities, means).
pub const Scale = enum { raw, natural };

/// What a metric needs beyond predictions and labels.
pub const Ctx = struct {
    objective: Objective,
    /// Scores per row: the class count under softmax, else 1. Layout `scores[r * k + c]`.
    k: usize = 1,
    quantile_alpha: f64 = 0.5,
    huber_slope: f64 = 1.0,
};

/// Score `scores` (on `scale`) against `labels` by `m`; `weights` empty for none. Rank and
/// argmax metrics use raw scores as they are (the links are monotone), log losses use their
/// stable raw forms, and the rest score natural-scale predictions.
pub fn evaluate(
    gpa: std.mem.Allocator,
    m: Metric,
    ctx: Ctx,
    scores: []const f32,
    scale: Scale,
    labels: []const f32,
    weights: []const f32,
) !f64 {
    const w = weights.len != 0;
    switch (m) {
        .auc => return if (w) try aucW(gpa, scores, labels, weights) else try auc(gpa, scores, labels),
        .aucpr => return try averagePrecision(gpa, scores, labels, weights),
        .logloss => return switch (scale) {
            .raw => if (w) loglossW(scores, labels, weights) else logloss(scores, labels),
            .natural => if (w) loglossProbW(scores, labels, weights) else loglossProb(scores, labels),
        },
        .error_rate => return errorRate(scores, labels, weights, if (scale == .raw) 0 else 0.5),
        .accuracy => {
            if (ctx.k == 1) return 1 - errorRate(scores, labels, weights, if (scale == .raw) 0 else 0.5);
            return if (w) accuracyW(scores, labels, ctx.k, weights) else accuracy(scores, labels, ctx.k);
        },
        .mlogloss => return switch (scale) {
            .raw => if (w) mloglossW(scores, labels, ctx.k, weights) else mlogloss(scores, labels, ctx.k),
            .natural => if (w) mloglossProbW(scores, labels, ctx.k, weights) else mloglossProb(scores, labels, ctx.k),
        },
        else => {},
    }
    // Value metrics: Poisson's raw score is a log mean; every other regression raw is its value.
    var owned: []f32 = &.{};
    defer gpa.free(owned);
    var pred = scores;
    if (scale == .raw and ctx.objective == .poisson) {
        owned = try gpa.alloc(f32, scores.len);
        for (owned, scores) |*o, r| o.* = @exp(r);
        pred = owned;
    }
    return switch (m) {
        .rmse => if (w) rmseW(pred, labels, weights) else rmse(pred, labels),
        .mae => mae(pred, labels, weights),
        .r2 => r2(pred, labels, weights),
        .pinball => pinball(pred, labels, weights, ctx.quantile_alpha),
        .mphe => mphe(pred, labels, weights, ctx.huber_slope),
        .poisson_nloglik => poissonNloglik(pred, labels, weights),
        else => unreachable, // handled above
    };
}

// The scoring functions live in the base module metric (router.zig `base`, decision D4), shared
// by every part; re-exported so `metric.auc` and the rest keep working here.
pub const auc = base_metric.auc;
pub const logloss = base_metric.logloss;
pub const loglossProb = base_metric.loglossProb;
pub const rmse = base_metric.rmse;
pub const mlogloss = base_metric.mlogloss;
pub const mloglossProb = base_metric.mloglossProb;
pub const accuracy = base_metric.accuracy;
pub const aucW = base_metric.aucW;
pub const loglossW = base_metric.loglossW;
pub const loglossProbW = base_metric.loglossProbW;
pub const rmseW = base_metric.rmseW;
pub const mloglossW = base_metric.mloglossW;
pub const mloglossProbW = base_metric.mloglossProbW;
pub const accuracyW = base_metric.accuracyW;
pub const mae = base_metric.mae;
pub const pinball = base_metric.pinball;
pub const mphe = base_metric.mphe;
pub const poissonNloglik = base_metric.poissonNloglik;
pub const averagePrecision = base_metric.averagePrecision;
pub const errorRate = base_metric.errorRate;
pub const r2 = base_metric.r2;
