// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zarbor — tabular models on binned data: gradient-boosted trees, random forest
//! and linear/logistic regression, plus cross-validation and tuning.

pub const config = @import("config.zig");
/// Base module (router.zig `base`), re-exported so `zarbor.csv` keeps working.
pub const csv = @import("csv");
/// Base module (router.zig `base`), re-exported so `zarbor.csv_profile` keeps working.
pub const csv_profile = @import("profile");
pub const data = @import("data.zig");
pub const hist = @import("hist.zig");
pub const split = @import("split.zig");
pub const metric = @import("metric.zig");
/// The zstrata library (folded copy in src/vendor/zstrata, router.zig `base`), re-exported for the CLI.
pub const zstrata = @import("zstrata");
pub const prof = @import("prof.zig");
pub const tree = @import("tree.zig");
pub const booster = @import("booster.zig");
pub const goss = @import("goss.zig");
pub const forest = @import("forest.zig");
pub const linear = @import("linear.zig");
pub const lin_solve = @import("lin_solve.zig");
pub const objective = @import("objective.zig");
pub const model = @import("model.zig");
pub const fitted = @import("fitted.zig");
pub const cv = @import("cv.zig");
/// Base module (router.zig `base`): dealing rows into folds (also as `cv.assignFolds`).
pub const folds = @import("folds");
pub const tune = @import("tune.zig");
pub const explain = @import("explain.zig");
/// Base module (router.zig `base`), re-exported so `zarbor.record` keeps working.
pub const record = @import("record");
/// Base module (router.zig `base`), re-exported so `zarbor.inspect` keeps working.
pub const inspect = @import("inspect");
// Reached by the tests in test/trees/ (W3: tests import the part by name).
pub const bin_edges = @import("bin_edges.zig");
pub const builder = @import("builder.zig");
pub const symmetric = @import("symmetric.zig");
pub const label_encoder = @import("label_encoder.zig");
pub const leaf_linear = @import("leaf_linear.zig");
pub const partition = @import("partition.zig");
pub const schema = @import("schema.zig");
