// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zneuro: neural networks that scale from one CPU core to the whole GPU.
//! One spec and one parameter layout, several backends, chosen by
//! measurement. The measurements: docs/archive/ (the plans) and docs/history/.

pub const spec = @import("engine/spec.zig");
pub const Spec = spec.Spec;
pub const reference = @import("engine/reference.zig");
pub const cpu = @import("engine/cpu.zig");
pub const vulkan = @import("engine/vulkan.zig");
pub const vk_trainer = @import("engine/vk_trainer.zig");
pub const trainer = @import("engine/trainer.zig");
pub const Trainer = trainer.Trainer;
pub const placement = @import("engine/placement.zig");
pub const eval = @import("engine/eval.zig");
pub const sweep = @import("engine/sweep.zig");
pub const data = @import("engine/data.zig");
pub const fit = @import("engine/fit.zig");
pub const targets = @import("engine/targets.zig");
pub const model = @import("table/model.zig");
pub const table = @import("table/table.zig");
pub const recipe = @import("engine/recipe.zig");
pub const runrec = @import("table/runrec.zig");
pub const table_cv = @import("table/table_cv.zig");
pub const groups = @import("table/groups.zig");
pub const challenges = @import("challenges/challenges.zig");
pub const checkable = @import("challenges/checkable.zig");
pub const volumes = @import("challenges/volumes.zig");
pub const timestack = @import("challenges/timestack.zig");
/// Base module (router.zig `base`), re-exported so `zneuro.errors` keeps working.
pub const errors = @import("errors");
/// Base module errmap (router.zig `base`), under its old name so callers keep working.
pub const errors_records = @import("errmap");
pub const assemble = @import("engine/assemble.zig");
pub const conv = @import("engine/conv.zig");
pub const runner = @import("engine/runner.zig");

test {
    _ = errors;
    _ = runrec;
    _ = table_cv;
    _ = groups;
    _ = conv;
    _ = runner;
    _ = assemble;
    _ = recipe;
    _ = challenges;
    _ = checkable;
    _ = volumes;
    _ = timestack;
    _ = data;
    _ = fit;
    _ = targets;
    _ = model;
    _ = table;
    _ = sweep;
    _ = eval;
    _ = trainer;
    _ = placement;
    _ = vk_trainer;
    _ = spec;
    _ = reference;
    _ = cpu;
    _ = vulkan;
}
