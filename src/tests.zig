// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root. Tests live in src/test/, not beside the code they test.

const std = @import("std");

test {
    // The tests.
    _ = @import("test/bin_test.zig");
    _ = @import("test/booster_test.zig");
    _ = @import("test/csv_test.zig");
    _ = @import("test/explain_test.zig");
    _ = @import("test/extra_train_test.zig");
    _ = @import("test/fastpath_test.zig");
    _ = @import("test/cv_test.zig");
    _ = @import("test/linear_test.zig");
    _ = @import("test/losses_test.zig");
    _ = @import("test/metric_test.zig");
    _ = @import("test/model_test.zig");
    _ = @import("test/multiclass_test.zig");
    _ = @import("test/pool_test.zig");
    _ = @import("test/inspect_test.zig");
    _ = @import("test/radix_test.zig");
    _ = @import("test/record_test.zig");
    _ = @import("test/split_test.zig");
    _ = @import("test/symmetric_test.zig");
    _ = @import("test/sweep_test.zig");
    _ = @import("test/tune_test.zig");
    _ = @import("test/weights_test.zig");

    // Compile coverage: every module, so none escapes the test build.
    // Add a new module here as well as in root.zig. The CLI (src/cli/) is
    // compiled by `zig build` and `zig build check`.
    std.testing.refAllDecls(@import("bin_edges.zig"));
    std.testing.refAllDecls(@import("builder.zig"));
    std.testing.refAllDecls(@import("booster.zig"));
    std.testing.refAllDecls(@import("config.zig"));
    std.testing.refAllDecls(@import("csv"));
    std.testing.refAllDecls(@import("csv_profile.zig"));
    std.testing.refAllDecls(@import("cv.zig"));
    std.testing.refAllDecls(@import("folds"));
    std.testing.refAllDecls(@import("explain.zig"));
    std.testing.refAllDecls(@import("data.zig"));
    std.testing.refAllDecls(@import("label_encoder.zig"));
    std.testing.refAllDecls(@import("goss.zig"));
    std.testing.refAllDecls(@import("forest.zig"));
    std.testing.refAllDecls(@import("fitted.zig"));
    std.testing.refAllDecls(@import("hist.zig"));
    std.testing.refAllDecls(@import("split.zig"));
    std.testing.refAllDecls(@import("symmetric.zig"));
    std.testing.refAllDecls(@import("linear.zig"));
    std.testing.refAllDecls(@import("lin_solve.zig"));
    std.testing.refAllDecls(@import("metric.zig"));
    std.testing.refAllDecls(@import("model.zig"));
    std.testing.refAllDecls(@import("leaf_linear.zig"));
    std.testing.refAllDecls(@import("objective.zig"));
    std.testing.refAllDecls(@import("partition.zig"));
    std.testing.refAllDecls(@import("pool"));
    std.testing.refAllDecls(@import("prof.zig"));
    std.testing.refAllDecls(@import("inspect"));
    std.testing.refAllDecls(@import("radix"));
    std.testing.refAllDecls(@import("metric"));
    std.testing.refAllDecls(@import("record"));
    std.testing.refAllDecls(@import("root.zig"));
    std.testing.refAllDecls(@import("schema.zig"));
    std.testing.refAllDecls(@import("tree.zig"));
    std.testing.refAllDecls(@import("tune.zig"));
}
