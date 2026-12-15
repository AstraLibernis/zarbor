// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The types every challenge kind shares: which challenge (`Kind`,
//! `Challenge`), its rows (`Set`) and how it scored (`Score`). Their own
//! file so the kinds kept elsewhere (checkable.zig, volumes.zig,
//! timestack.zig) import them without importing challenges.zig, which
//! imports them (no import cycle). challenges.zig re-exports every name.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("../engine/spec.zig");
const recipe = @import("../engine/recipe.zig");

pub const Kind = enum {
    spirals,
    maze,
    galaxy,
    noisy,
    smooth,
    life,
    rule,
    // Exact answers, checked on every input where possible (checkable.zig).
    tictactoe,
    brackets,
    connect,
    parity,
    sorting,
    // A 3D rule on a stack of boards (volumes.zig).
    volume,
    // The next board from the last three (timestack.zig).
    history,

    /// Classification (scored by share right) or regression (scored by
    /// share of the variance explained).
    pub fn classifies(k: Kind) bool {
        return switch (k) {
            .galaxy, .noisy, .smooth => false,
            else => true,
        };
    }
};

pub const Challenge = struct {
    kind: Kind,
    level: u32,
    /// Training and test rows.
    rows: usize = 20_000,
    test_rows: usize = 5000,
    /// The data's seed (the picture itself: the maze, the points).
    seed: u64 = 1,
    /// `volume`: the stack's depth, height and width (volumes.zig).
    /// `history`: its boards' height and width in [1], [2] (timestack.zig).
    vol: [3]u32 = .{ 8, 8, 8 },
    /// `history` only: the three boards as 3 channels of one flat board
    /// (false: as a volume 3 deep).
    channels: bool = false,
};

/// The most training (or test) rows `make` will build.
pub const max_rows: usize = 1 << 28;

pub const Set = struct {
    challenge: Challenge,
    /// `inputs` wide, `outputs` targets, row after row.
    inputs: u32,
    x: []f32,
    y: []f32,
    tx: []f32,
    ty: []f32,
    outputs: u32,
    /// The softmax groups (one for spirals and maze, one per cell for
    /// life). Owned.
    groups: []spec_mod.Group = &.{},
    /// life only: the inputs as a grid.
    grid: ?spec_mod.Grid = null,
    /// maze only: walls[py * px + px_], side px.
    walls: []bool = &.{},
    px: u32 = 0,
    /// Exact-answer kinds tested on every input: per test row, whether
    /// training drew that input too (empty: not known). Owned.
    seen: []bool = &.{},

    pub fn deinit(s: *Set, gpa: Allocator) void {
        for ([_][]f32{ s.x, s.y, s.tx, s.ty }) |b| gpa.free(b);
        gpa.free(s.walls);
        gpa.free(s.seen);
        gpa.free(s.groups);
        s.* = undefined;
    }

    /// The loss to train with. Points into the set: keep it alive.
    pub fn loss(s: *const Set) spec_mod.Loss {
        return if (s.challenge.kind.classifies()) .{ .softmax_groups = s.groups } else .mse;
    }

    /// Trains on the set's training rows; the recipe gets the set's grid
    /// when it has none. The result's loss points into the set: keep the
    /// set alive while using it. Caller deinits.
    pub fn train(s: *const Set, gpa: Allocator, io: std.Io, r_in: recipe.Recipe, where: recipe.Where) !recipe.Trained {
        var r = r_in;
        if (r.grid == null) r.grid = s.grid;
        return recipe.train(gpa, io, r, s.loss(), s.x, s.y, s.inputs, s.outputs, s.challenge.rows, where);
    }
};

pub const Score = struct {
    /// Higher is better, 1 at best: share right (spirals, maze, boards), or
    /// share of the variance explained (galaxy, noisy, smooth).
    value: f64,
    /// galaxy, noisy, smooth: error as a share of the variance (1 − value);
    /// ratios of errors ("2x lower") are read here.
    unexplained: f64 = std.math.nan(f64),
    /// maze: share of pixel centres right, and whether all are.
    pixels: f64 = std.math.nan(f64),
    redrawn: bool = false,
    /// life: share of test boards with every cell right.
    whole: f64 = std.math.nan(f64),
    /// Exact-answer kinds: `value` and `whole` again on the test inputs
    /// training never drew, and how many there are (NaN, 0: not known, or
    /// every input was drawn). The full score counts inputs the network
    /// trained on; this one is generalisation.
    unseen: f64 = std.math.nan(f64),
    unseen_whole: f64 = std.math.nan(f64),
    unseen_rows: usize = 0,
};
