// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The problems and the baseline recipe that `gradients` sweeps its knobs over and that
//! `matrix` (gradients' `matrix` mode) uses too. Their own file so matrix.zig need not import
//! gradients.zig, which imports matrix.zig (no import cycle).

const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

pub const problems = [_]ch.Challenge{
    .{ .kind = .spirals, .level = 3 },
    .{ .kind = .spirals, .level = 8 },
    .{ .kind = .maze, .level = 8 },
    .{ .kind = .maze, .level = 16 },
    .{ .kind = .galaxy, .level = 2 },
    .{ .kind = .galaxy, .level = 8 },
    .{ .kind = .noisy, .level = 3 },
    .{ .kind = .smooth, .level = 20 },
};

pub const base: Recipe = .{ .steps = 30_000, .batch = 64, .patience = 20 };
