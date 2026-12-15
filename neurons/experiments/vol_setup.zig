// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The training setup of the volume experiments: `volshape` sweeps stacks with it, and
//! `volwindow`, `volhub` and `timestack` start from it. Its own file so those import it
//! instead of the volshape program.

const zn = @import("zneuro");
const Recipe = zn.recipe.Recipe;

pub const steps = 3000;
pub const cells_per_step = 4096;
pub const test_cells = 131072;

pub fn cellsOf(v: [3]u32) usize {
    return @as(usize, v[0]) * v[1] * v[2];
}

/// One 3x3x3 cube block of 16 then a 1x1 answer per cell, about
/// `cells_per_step` cells a step, nothing held back (volwindow changes
/// the window).
pub fn recipeFor(train_vols: usize, cells: usize, n_steps: usize, run: usize) Recipe {
    const per_step = @max(1, @min(train_vols, (cells_per_step + cells / 2) / cells));
    return .{
        .layers = &.{},
        .blocks = &.{16},
        .block_k = 3,
        .block_solid = .cube,
        .batch = per_step,
        .steps = n_steps,
        .holdout = 0,
        .seed = 100 + run,
        .shuffle_seed = 100 + run,
    };
}
