// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root of neurons (plans/zarbor/PLAN.md W3): one file per source file of neurons/src (the same
//! folders) and per experiment (experiments/), reaching them by name (`zneuro`, `experiments`).
//! The capability gate (capability.zig) is its own build: `zig build neurons-capability`.

test {
    _ = @import("challenges/challenges.zig");
    _ = @import("challenges/checkable.zig");
    _ = @import("challenges/timestack.zig");
    _ = @import("challenges/volumes.zig");
    _ = @import("engine/assemble.zig");
    _ = @import("engine/conv.zig");
    _ = @import("engine/cpu.zig");
    _ = @import("engine/data.zig");
    _ = @import("engine/eval.zig");
    _ = @import("engine/fit.zig");
    _ = @import("engine/placement.zig");
    _ = @import("engine/recipe.zig");
    _ = @import("engine/reference.zig");
    _ = @import("engine/rowmath.zig");
    _ = @import("engine/runner.zig");
    _ = @import("engine/spec.zig");
    _ = @import("engine/sweep.zig");
    _ = @import("engine/targets.zig");
    _ = @import("engine/trainer.zig");
    _ = @import("engine/vk_trainer.zig");
    _ = @import("engine/vulkan.zig");
    _ = @import("table/groups.zig");
    _ = @import("table/model.zig");
    _ = @import("table/table.zig");
    _ = @import("table/table_cv.zig");
    _ = @import("experiments/combo.zig");
    _ = @import("experiments/gradients.zig");
    _ = @import("experiments/history.zig");
    _ = @import("experiments/hubgroups.zig");
    _ = @import("experiments/placecost.zig");
    _ = @import("experiments/selfplay.zig");
    _ = @import("experiments/shapeproof.zig");
    _ = @import("experiments/shapes.zig");
}
