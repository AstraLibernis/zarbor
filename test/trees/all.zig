// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root of the trees (plans/zarbor/PLAN.md W3). The tests reach the code through the `zarbor`
//! module and the base modules, by name.

const std = @import("std");
const zarbor = @import("zarbor");

test {
    // The tests.
    _ = @import("bin_test.zig");
    _ = @import("booster_test.zig");
    _ = @import("csv_test.zig");
    _ = @import("explain_test.zig");
    _ = @import("extra_train_test.zig");
    _ = @import("fastpath_test.zig");
    _ = @import("cv_test.zig");
    _ = @import("linear_test.zig");
    _ = @import("losses_test.zig");
    _ = @import("metric_test.zig");
    _ = @import("model_test.zig");
    _ = @import("multiclass_test.zig");
    _ = @import("inspect_test.zig");
    _ = @import("record_test.zig");
    _ = @import("split_test.zig");
    _ = @import("symmetric_test.zig");
    _ = @import("sweep_test.zig");
    _ = @import("tune_test.zig");
    _ = @import("weights_test.zig");

    // Compile coverage: every module, so none escapes the test build.
    // Add a new module here as well as in src/root.zig. The CLI (src/cli/) is
    // compiled by `zig build` and `zig build check`.
    std.testing.refAllDecls(zarbor.bin_edges);
    std.testing.refAllDecls(zarbor.builder);
    std.testing.refAllDecls(zarbor.booster);
    std.testing.refAllDecls(zarbor.config);
    std.testing.refAllDecls(@import("csv"));
    std.testing.refAllDecls(@import("profile"));
    std.testing.refAllDecls(zarbor.cv);
    std.testing.refAllDecls(@import("folds"));
    std.testing.refAllDecls(zarbor.explain);
    std.testing.refAllDecls(zarbor.data);
    std.testing.refAllDecls(zarbor.label_encoder);
    std.testing.refAllDecls(zarbor.goss);
    std.testing.refAllDecls(zarbor.forest);
    std.testing.refAllDecls(zarbor.fitted);
    std.testing.refAllDecls(zarbor.hist);
    std.testing.refAllDecls(zarbor.split);
    std.testing.refAllDecls(zarbor.symmetric);
    std.testing.refAllDecls(zarbor.linear);
    std.testing.refAllDecls(zarbor.lin_solve);
    std.testing.refAllDecls(zarbor.metric);
    std.testing.refAllDecls(zarbor.model);
    std.testing.refAllDecls(zarbor.leaf_linear);
    std.testing.refAllDecls(zarbor.objective);
    std.testing.refAllDecls(zarbor.partition);
    std.testing.refAllDecls(@import("zstrata"));
    std.testing.refAllDecls(zarbor.prof);
    std.testing.refAllDecls(@import("inspect"));
    std.testing.refAllDecls(@import("metric"));
    std.testing.refAllDecls(@import("record"));
    std.testing.refAllDecls(zarbor);
    std.testing.refAllDecls(zarbor.schema);
    std.testing.refAllDecls(zarbor.tree);
    std.testing.refAllDecls(zarbor.tune);
}
