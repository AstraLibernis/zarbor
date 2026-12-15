// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zneuro: neural networks that scale from one CPU core to the whole GPU.
//! One spec and one parameter layout, several backends, chosen by
//! measurement. See docs/PLAN.md.

pub const spec = @import("spec.zig");
pub const Spec = spec.Spec;
pub const reference = @import("reference.zig");
pub const cpu = @import("cpu.zig");
pub const vulkan = @import("vulkan.zig");
pub const vk_trainer = @import("vk_trainer.zig");
pub const trainer = @import("trainer.zig");
pub const Trainer = trainer.Trainer;
pub const placement = @import("placement.zig");
pub const eval = @import("eval.zig");
pub const sweep = @import("sweep.zig");
pub const data = @import("data.zig");
pub const fit = @import("fit.zig");
pub const targets = @import("targets.zig");
pub const model = @import("model.zig");
pub const table = @import("table.zig");
pub const recipe = @import("recipe.zig");
pub const runrec = @import("runrec.zig");
pub const table_cv = @import("table_cv.zig");
pub const groups = @import("groups.zig");
pub const challenges = @import("challenges.zig");
pub const checkable = @import("checkable.zig");
pub const volumes = @import("volumes.zig");
pub const timestack = @import("timestack.zig");
/// Base module (router.zig `base`), re-exported so `zneuro.errors` keeps working.
pub const errors = @import("errors");
/// Base module errmap (router.zig `base`), under its old name so callers keep working.
pub const errors_records = @import("errmap");
pub const assemble = @import("assemble.zig");
pub const conv = @import("conv.zig");
pub const runner = @import("runner.zig");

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
