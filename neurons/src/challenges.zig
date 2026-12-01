// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Problems with known answers, each a ladder from easy to hard, each with
//! an exact score. They test how zneuro is made: a change to the library
//! is judged by what it does to these numbers (the capability gate,
//! src/capability.zig), and a new kind of data is first tried here.
//! `runMany` trains and scores any set of (setting, challenge) x seeds
//! through `zneuro.runner` (every experiment uses it).
//!
//! - spirals, level = arms (three turns each): which arm is a point on.
//!   Score: share of test points right.
//! - maze, level = cells per side: a perfect maze drawn as (2·level + 1)²
//!   pixels; wall or open at a point. Score: share right; also the share of
//!   pixel centres right and whether every one is (the maze redrawn).
//! - galaxy, level = windings × 2: brightness of a bulge plus two
//!   log-spiral arms. Score: share of the variance explained (R², 1 is
//!   perfect, 0 is knowing only the mean, below 0 worse than that).
//! - noisy, level = training rows / 100: y = sin(2·x0)·x1 + x2² over 5
//!   inputs (2 unused), noise sd 0.3 on the training rows only. Score:
//!   share of the true function's variance explained. Tests over-learning.
//! - smooth, level = training rows / 1000: y = x0·x1 + sin(π·x2)·x3, clean.
//!   Score: share of the variance explained. Tests how finely training
//!   settles.
//!
//! Every score is higher-is-better, 1 at best. For the three regressions
//! `Score.unexplained` = 1 − score is the error as a share of the variance
//! (the number the tables in docs/PLAN.md up to 2026-11-25 show).
//!
//! - life, level = board side: Conway's Game of Life, one generation on an
//!   n × n board with dead cells beyond the edge. Input: the board (a grid,
//!   0 or 1 per cell); target: the next board, a two-way choice per cell.
//!   Score: share of cells right; also the share of boards entirely right.
//!   The rule is local (each cell and its 8 neighbours), so it is the test
//!   of conv layers ("blocks") against dense ones ("walls").
//!
//! - rule, level = index into `rules`: grid rules on a 10 × 10 board that
//!   each read a different neighbourhood (the full square, the plus, the
//!   diagonals, a reach-2 star, the row above). Scored as life. They test
//!   whether a block's patch shape (spec.Patch) should match the rule.
//!
//! Inputs are in [-1, 1]: two coordinates for the pictures, 5 or 4 for the
//! regressions; life's and rule's are the cells.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const recipe = @import("recipe.zig");
const runner = @import("runner.zig");
const conv = @import("conv.zig");
const checkable = @import("checkable.zig");
const volumes = @import("volumes.zig");
const timestack = @import("timestack.zig");

/// One setting on one challenge, for `runMany`.
pub const Job = struct {
    /// Its seed is the base seed (seed p trains from seed + p); its grid,
    /// when null, is the set's.
    recipe: recipe.Recipe,
    set: *const Set,
    /// Read the first block's patch off each trained seed (conv.weightMap,
    /// then conv.maskFrom at this share of the largest) into `Outcome.mask`.
    read_mask: ?f64 = null,
    /// Where its seeds train (runner.Task.on).
    on: runner.Pin = .auto,
};

/// One finished seed of a `runMany` job.
pub const Outcome = struct {
    score: Score = .{ .value = std.math.nan(f64) },
    secs: f64 = 0,
    best_step: usize = 0,
    on_card: bool = false,
    /// The read-off patch, when the job asked for it (`Job.read_mask`).
    mask: spec_mod.Mask = 0,
    /// False when the run or its scoring failed (logged).
    ok: bool = false,
};

/// Several runs of one setting as one line: over the runs that finished
/// (`ok` of them), the mean and sample deviation of the score, and the
/// means of `whole` and of the seconds. NaN when none finished.
pub const Summary = struct { mean: f64, sd: f64, whole: f64, secs: f64, ok: usize };

pub fn summarize(outs: []const Outcome) Summary {
    var s: Summary = .{ .mean = 0, .sd = 0, .whole = 0, .secs = 0, .ok = 0 };
    for (outs) |o| if (o.ok) {
        s.mean += o.score.value;
        s.whole += o.score.whole;
        s.secs += o.secs;
        s.ok += 1;
    };
    if (s.ok == 0) {
        const nan = std.math.nan(f64);
        return .{ .mean = nan, .sd = nan, .whole = nan, .secs = nan, .ok = 0 };
    }
    const n: f64 = @floatFromInt(s.ok);
    s.mean /= n;
    s.whole /= n;
    s.secs /= n;
    for (outs) |o| if (o.ok) {
        s.sd += (o.score.value - s.mean) * (o.score.value - s.mean);
    };
    s.sd = @sqrt(s.sd / @max(n - 1, 1));
    return s;
}

/// The share of a two-way-per-group set's test answers that are the first
/// option ("dead" on boards and volumes): what answering it everywhere
/// scores. Groups may sit anywhere in the outputs.
pub fn firstOptionShare(s: *const Set) f64 {
    var first: usize = 0;
    for (0..s.challenge.test_rows) |row| for (s.groups) |g| {
        if (s.ty[row * s.outputs + g.start] > 0.5) first += 1;
    };
    return @as(f64, @floatFromInt(first)) / @as(f64, @floatFromInt(s.challenge.test_rows * s.groups.len));
}

/// Trains and scores every job from `seeds` seeds through `runner.run`
/// (every CPU thread and the card, placed by trial). Job j, seed s lands
/// in `out[j * seeds + s]`. The sets must outlive the call.
pub fn runMany(gpa: Allocator, io: std.Io, jobs: []const Job, seeds: usize, out: []Outcome, opts: runner.Options) !runner.Stats {
    std.debug.assert(out.len == jobs.len * seeds);
    @memset(out, .{});
    const tasks = try gpa.alloc(runner.Task, jobs.len);
    defer gpa.free(tasks);
    for (tasks, jobs) |*t, j| {
        var r = j.recipe;
        if (r.grid == null) r.grid = j.set.grid;
        t.* = .{ .recipe = r, .loss = j.set.loss(), .raw = j.set.x, .y = j.set.y, .n_in = j.set.inputs, .n_out = j.set.outputs, .rows = j.set.challenge.rows, .seeds = seeds, .on = j.on };
    }
    const Ctx = struct {
        jobs: []const Job,
        seeds: usize,
        out: []Outcome,
        fn done(ptr: *anyopaque, task: usize, seed: usize, tr: *const recipe.Trained, on_card: bool) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            const o = &c.out[task * c.seeds + seed];
            o.* = .{ .secs = tr.secs, .best_step = tr.report.best_step, .on_card = on_card };
            o.score = score(std.heap.smp_allocator, c.jobs[task].set, tr) catch |err| {
                std.log.err("scoring job {d} seed {d}: {t}", .{ task, seed, err });
                return;
            };
            if (c.jobs[task].read_mask) |frac| {
                const map = conv.weightMap(std.heap.smp_allocator, tr.spec, tr.params, 0) catch |err| {
                    std.log.err("reading the patch of job {d} seed {d}: {t}", .{ task, seed, err });
                    return;
                };
                defer std.heap.smp_allocator.free(map);
                o.mask = conv.maskFrom(map, frac);
            }
            o.ok = true;
        }
    };
    var ctx: Ctx = .{ .jobs = jobs, .seeds = seeds, .out = out };
    return runner.run(gpa, io, tasks, &ctx, Ctx.done, opts);
}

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

/// A grid rule: a cell's next state from how many live cells it sees in
/// its neighbourhood (not counting itself): born (dead now) or survives
/// (alive now) when that count's bit is set. `wind` rules instead apply
/// elementary automaton rule 110 to the three cells of the row above.
pub const Rule = struct {
    name: []const u8,
    patch: spec_mod.Patch,
    reach: u32,
    born: u32 = 0,
    survive: u32 = 0,
    wind: bool = false,
    /// A neighbourhood of any shape over the (2·reach + 1)² window, bit
    /// (ky·k + kx), in place of `patch` (the centre bit is ignored: the
    /// centre is the cell itself, which decides born or survive).
    mask: ?u64 = null,

    /// The patch a block needs to see this rule exactly: the neighbourhood
    /// and the cell itself.
    pub fn needs(r: Rule) u64 {
        const k = 2 * r.reach + 1;
        const centre = @as(u64, 1) << @intCast(r.reach * k + r.reach);
        return (r.mask orelse r.patch.mask(r.reach)) | centre;
    }
};

/// Rule levels from here on are `randomRule(level - random_rules)`.
pub const random_rules = 100;
/// How many random rules there are.
pub const random_rule_count = 100;

/// Random rule `i` (deterministic): 3 to 8 cells anywhere in the 5x5
/// window around the cell (not the cell itself), born on a random set of
/// live counts, surviving on another. A test of shapes that nobody picked.
pub fn randomRule(i: u32) Rule {
    var prng: std.Random.DefaultPrng = .init(0x5eed_0000 + @as(u64, i));
    const r = prng.random();
    const n = 3 + r.uintLessThan(u32, 6);
    var mask: u64 = 0;
    var have: u32 = 0;
    while (have < n) {
        const p = r.uintLessThan(u6, 25);
        if (p == 12 or (mask >> p) & 1 == 1) continue; // 12: the centre
        mask |= @as(u64, 1) << p;
        have += 1;
    }
    // Counts 0..n; at least one birth count (not 0) and one count that
    // kills, so the rule changes boards both ways.
    var born: u32 = 0;
    var survive: u32 = 0;
    while (born == 0) {
        for (1..n + 1) |c| if (r.float(f32) < 0.3) {
            born |= @as(u32, 1) << @intCast(c);
        };
    }
    const all = (@as(u32, 1) << @intCast(n + 1)) - 1;
    while (survive == 0 or survive == all) {
        survive = 0;
        for (0..n + 1) |c| if (r.float(f32) < 0.5) {
            survive |= @as(u32, 1) << @intCast(c);
        };
    }
    return .{ .name = "random (5x5 window)", .patch = .square, .reach = 2, .born = born, .survive = survive, .mask = mask };
}

/// The rule a `rule` challenge's level names.
pub fn ruleOf(level: u32) Rule {
    return if (level >= random_rules) randomRule(level - random_rules) else rules[level];
}

pub const rules = [_]Rule{
    .{ .name = "square (Life, 8 neighbours)", .patch = .square, .reach = 1, .born = 1 << 3, .survive = 1 << 2 | 1 << 3 },
    .{ .name = "plus (4 neighbours)", .patch = .plus, .reach = 1, .born = 1 << 2, .survive = 1 << 1 | 1 << 2 },
    .{ .name = "x (4 diagonals)", .patch = .x, .reach = 1, .born = 1 << 2, .survive = 1 << 1 | 1 << 2 },
    .{ .name = "star, reach 2 (16 cells)", .patch = .star, .reach = 2, .born = 1 << 4 | 1 << 5, .survive = 1 << 3 | 1 << 4 | 1 << 5 | 1 << 6 },
    .{ .name = "wind (rule 110 from the row above)", .patch = .above, .reach = 1, .wind = true },
};

pub const rule_side = 10;

/// One step of `rule` on an n × n board (dead beyond the edge), as a
/// two-way target per cell like `lifeStep`.
pub fn ruleStep(rule: Rule, n: u32, board: []const f32, target: []f32) void {
    var cv = rule.patch.conv(1, rule.reach);
    if (rule.mask) |m| cv.mask = m;
    const r: i64 = rule.reach;
    const at = struct {
        fn f(b: []const f32, side: u32, yy: i64, xx: i64) bool {
            if (yy < 0 or xx < 0 or yy >= side or xx >= side) return false;
            return b[@as(usize, @intCast(yy)) * side + @as(usize, @intCast(xx))] > 0.5;
        }
    }.f;
    for (0..n) |y| for (0..n) |x| {
        const yi: i64 = @intCast(y);
        const xi: i64 = @intCast(x);
        const next = if (rule.wind) blk: {
            const pattern = @as(u3, @intFromBool(at(board, n, yi - 1, xi - 1))) << 2 |
                @as(u3, @intFromBool(at(board, n, yi - 1, xi))) << 1 |
                @as(u3, @intFromBool(at(board, n, yi - 1, xi + 1)));
            break :blk (@as(u8, 110) >> pattern) & 1 == 1;
        } else blk: {
            var live: u5 = 0;
            for (0..cv.k) |ky| for (0..cv.k) |kx| {
                if (ky == rule.reach and kx == rule.reach) continue;
                if (!cv.sees(ky, kx)) continue;
                if (at(board, n, yi + @as(i64, @intCast(ky)) - r, xi + @as(i64, @intCast(kx)) - r)) live += 1;
            };
            const set = if (at(board, n, yi, xi)) rule.survive else rule.born;
            break :blk (set >> live) & 1 == 1;
        };
        target[2 * (y * n + x)] = if (next) 0 else 1;
        target[2 * (y * n + x) + 1] = if (next) 1 else 0;
    };
}

/// Inputs per row of a challenge.
pub fn inputsOf(c: Challenge) u32 {
    return switch (c.kind) {
        .spirals, .maze, .galaxy => 2,
        .noisy => 5,
        .smooth => 4,
        .life => c.level * c.level,
        .rule => rule_side * rule_side,
        .tictactoe, .brackets, .connect, .parity, .sorting => checkable.inputsOf(c),
        .volume => volumes.inputsOf(c),
        .history => timestack.inputsOf(c),
    };
}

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

pub fn validate(c: Challenge) error{ BadLevel, NoRows, TooManyRows }!void {
    const ok = switch (c.kind) {
        .spirals => c.level >= 2 and c.level <= 64,
        .maze => c.level >= 1 and c.level <= 256,
        .galaxy => c.level >= 1 and c.level <= 64,
        .noisy, .smooth => c.level >= 1 and c.level <= 1000,
        .life => c.level >= 3 and c.level <= 64,
        .rule => c.level < rules.len or (c.level >= random_rules and c.level < random_rules + random_rule_count),
        .tictactoe, .brackets, .connect, .parity, .sorting => checkable.validLevel(c),
        .volume => volumes.validLevel(c),
        .history => timestack.validLevel(c),
    };
    if (c.rows == 0 or c.test_rows == 0) return error.NoRows;
    // Far past any challenge here; keeps rows x inputs from overflowing.
    if (c.rows > max_rows or c.test_rows > max_rows) return error.TooManyRows;
    if (!ok) return error.BadLevel;
}

/// The training and test rows of a challenge. For noisy and smooth the
/// level sets the training rows (`c.rows` is ignored); checkable kinds
/// test every input where they can (`c.test_rows` then ignored). Caller
/// deinits.
pub fn make(gpa: Allocator, c_in: Challenge) !Set {
    if (checkable.handles(c_in.kind)) {
        try validate(c_in);
        return checkable.make(gpa, c_in);
    }
    if (c_in.kind == .volume) {
        try validate(c_in);
        return volumes.make(gpa, c_in);
    }
    if (c_in.kind == .history) {
        try validate(c_in);
        return timestack.make(gpa, c_in);
    }
    var c = c_in;
    switch (c.kind) {
        .noisy => c.rows = 100 * @as(usize, c.level),
        .smooth => c.rows = 1000 * @as(usize, c.level),
        else => {},
    }
    try validate(c);
    var prng: std.Random.DefaultPrng = .init(c.seed);
    const r = prng.random();
    const outs: u32 = switch (c.kind) {
        .spirals => c.level,
        .maze => 2,
        .galaxy, .noisy, .smooth => 1,
        .life => 2 * c.level * c.level,
        .rule => 2 * rule_side * rule_side,
        .tictactoe, .brackets, .connect, .parity, .sorting => unreachable, // checkable.make
        .volume => unreachable, // volumes.make
        .history => unreachable, // timestack.make
    };
    const xin = inputsOf(c);
    const side: u32 = if (c.kind == .rule) rule_side else c.level;
    const per_cell = c.kind == .life or c.kind == .rule;
    const x = try gpa.alloc(f32, c.rows * xin);
    errdefer gpa.free(x);
    const y = try gpa.alloc(f32, c.rows * outs);
    errdefer gpa.free(y);
    const tx = try gpa.alloc(f32, c.test_rows * xin);
    errdefer gpa.free(tx);
    const ty = try gpa.alloc(f32, c.test_rows * outs);
    errdefer gpa.free(ty);
    const n_groups: usize = if (per_cell) side * side else 1;
    const groups = try gpa.alloc(spec_mod.Group, n_groups);
    errdefer gpa.free(groups);
    const glen: u32 = if (per_cell) 2 else outs;
    for (groups, 0..) |*g, i| g.* = .{ .start = @as(u32, @intCast(i)) * glen, .len = glen };
    var s: Set = .{ .challenge = c, .inputs = xin, .x = x, .y = y, .tx = tx, .ty = ty, .outputs = outs, .groups = groups };
    if (per_cell) s.grid = .{ .h = side, .w = side, .c = 1 };
    if (c.kind == .maze) {
        s.walls = try makeMaze(gpa, c.level, c.seed);
        s.px = 2 * c.level + 1;
    }
    for ([_]bool{ false, true }) |is_test| {
        const n: usize = if (is_test) c.test_rows else c.rows;
        const xs = if (is_test) tx else x;
        const ys = if (is_test) ty else y;
        for (0..n) |i| {
            const xr = xs[i * xin ..][0..xin];
            const yr = ys[i * outs ..][0..outs];
            switch (c.kind) {
                .spirals => spiralPoint(r, c.level, xr, yr),
                .maze => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    const wall = isWall(s.walls, s.px, xr);
                    yr[0] = if (wall) 1 else 0;
                    yr[1] = if (wall) 0 else 1;
                },
                .galaxy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = galaxy(@as(f32, @floatFromInt(c.level)) / 2, xr);
                },
                .noisy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = @sin(2 * xr[0]) * xr[1] + xr[2] * xr[2];
                    if (!is_test) yr[0] += 0.3 * r.floatNorm(f32);
                },
                .smooth => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = xr[0] * xr[1] + @sin(std.math.pi * xr[2]) * xr[3];
                },
                .life, .rule => {
                    // Each board's own density, 0.15 to 0.6, so boards with
                    // births, deaths and crowding all occur.
                    const density = 0.15 + 0.45 * r.float(f32);
                    for (xr) |*v| v.* = if (r.float(f32) < density) 1 else 0;
                    if (c.kind == .life) lifeStep(c.level, xr, yr) else ruleStep(ruleOf(c.level), side, xr, yr);
                },
                .tictactoe, .brackets, .connect, .parity, .sorting => unreachable, // checkable.make
                .volume => unreachable, // volumes.make
                .history => unreachable, // timestack.make
            }
        }
    }
    return s;
}

/// Scores a trained model on the set's test rows (and, for a maze, every
/// pixel centre).
pub fn score(gpa: Allocator, s: *const Set, tr: *const recipe.Trained) !Score {
    const c = s.challenge;
    const out = try gpa.alloc(f32, c.test_rows * s.outputs);
    defer gpa.free(out);
    try tr.predict(gpa, s.tx, c.test_rows, out);
    if (checkable.handles(c.kind)) return checkable.score(s, out);
    var res: Score = .{ .value = 0 };
    if (!c.kind.classifies()) {
        var mean: f64 = 0;
        for (s.ty) |v| mean += v;
        mean /= @floatFromInt(c.test_rows);
        var err: f64 = 0;
        var vari: f64 = 0;
        for (out, s.ty) |o, v| {
            err += (o - v) * (o - v);
            vari += (v - mean) * (v - mean);
        }
        res.unexplained = err / vari;
        res.value = 1 - res.unexplained;
        return res;
    }
    // Share of choices right (one per group), and of rows with all right.
    var right: usize = 0;
    var whole: usize = 0;
    for (0..c.test_rows) |r| {
        const o = out[r * s.outputs ..][0..s.outputs];
        const t = s.ty[r * s.outputs ..][0..s.outputs];
        var row_right: usize = 0;
        for (s.groups) |g| {
            if (std.mem.findMax(f32, o[g.start..][0..g.len]) == std.mem.findMax(f32, t[g.start..][0..g.len])) row_right += 1;
        }
        right += row_right;
        if (row_right == s.groups.len) whole += 1;
    }
    res.value = @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(c.test_rows * s.groups.len));
    if (c.kind == .life or c.kind == .rule or c.kind == .volume or c.kind == .history) res.whole = @as(f64, @floatFromInt(whole)) / @as(f64, @floatFromInt(c.test_rows));
    if (c.kind == .maze) {
        const px = s.px;
        const n = px * px;
        const centres = try gpa.alloc(f32, n * 2);
        defer gpa.free(centres);
        for (0..px) |iy| for (0..px) |ix| {
            const pf: f32 = @floatFromInt(px);
            centres[2 * (iy * px + ix)] = (@as(f32, @floatFromInt(ix)) + 0.5) / pf * 2 - 1;
            centres[2 * (iy * px + ix) + 1] = (@as(f32, @floatFromInt(iy)) + 0.5) / pf * 2 - 1;
        };
        const po = try gpa.alloc(f32, n * 2);
        defer gpa.free(po);
        try tr.predict(gpa, centres, n, po);
        var ok: usize = 0;
        for (0..n) |i| {
            if ((po[2 * i] > po[2 * i + 1]) == s.walls[i]) ok += 1;
        }
        res.pixels = @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(n));
        res.redrawn = ok == n;
    }
    return res;
}

fn spiralPoint(r: std.Random, arms: u32, x: []f32, y: []f32) void {
    const a = r.uintLessThan(u32, arms);
    const t = r.float(f32);
    const ang = t * 3 * 2 * std.math.pi + 2 * std.math.pi * @as(f32, @floatFromInt(a)) / @as(f32, @floatFromInt(arms));
    x[0] = t * @cos(ang);
    x[1] = t * @sin(ang);
    @memset(y, 0);
    y[a] = 1;
}

/// A perfect maze (one path between any two cells) by depth-first carving.
/// Caller frees.
pub fn makeMaze(gpa: Allocator, g: u32, seed: u64) ![]bool {
    const px = 2 * g + 1;
    const walls = try gpa.alloc(bool, px * px);
    errdefer gpa.free(walls);
    @memset(walls, true);
    const seen = try gpa.alloc(bool, g * g);
    defer gpa.free(seen);
    @memset(seen, false);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(seed ^ 0x6d617a65);
    const r = prng.random();
    try stack.append(gpa, 0);
    seen[0] = true;
    walls[px + 1] = false;
    const dirs = [_][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
    while (stack.items.len > 0) {
        const c = stack.items[stack.items.len - 1];
        const cx: i32 = @intCast(c % g);
        const cy: i32 = @intCast(c / g);
        var opts: [4]usize = undefined;
        var n: usize = 0;
        for (dirs, 0..) |d, k| {
            const nx = cx + d[0];
            const ny = cy + d[1];
            if (nx < 0 or ny < 0 or nx >= g or ny >= g) continue;
            if (seen[@as(u32, @intCast(ny)) * g + @as(u32, @intCast(nx))]) continue;
            opts[n] = k;
            n += 1;
        }
        if (n == 0) {
            _ = stack.pop();
            continue;
        }
        const d = dirs[opts[r.uintLessThan(usize, n)]];
        const nx: u32 = @intCast(cx + d[0]);
        const ny: u32 = @intCast(cy + d[1]);
        const ux: u32 = @intCast(cx);
        const uy: u32 = @intCast(cy);
        seen[ny * g + nx] = true;
        walls[(2 * ny + 1) * px + 2 * nx + 1] = false;
        walls[(uy + ny + 1) * px + ux + nx + 1] = false;
        try stack.append(gpa, ny * g + nx);
    }
    return walls;
}

fn isWall(walls: []const bool, px: u32, x: []const f32) bool {
    const pf: f32 = @floatFromInt(px);
    const ix: u32 = @min(px - 1, @as(u32, @trunc(@max(0, (x[0] + 1) * 0.5 * pf))));
    const iy: u32 = @min(px - 1, @as(u32, @trunc(@max(0, (x[1] + 1) * 0.5 * pf))));
    return walls[iy * px + ix];
}

/// One generation of Life on an n × n board (cells 0 or 1, dead beyond the
/// edge), as a two-way target per cell: (1, 0) dead, (0, 1) alive.
pub fn lifeStep(n: u32, board: []const f32, target: []f32) void {
    for (0..n) |y| for (0..n) |x| {
        var live: u32 = 0;
        for ([_]i32{ -1, 0, 1 }) |dy| for ([_]i32{ -1, 0, 1 }) |dx| {
            if (dx == 0 and dy == 0) continue;
            const yy = @as(i64, @intCast(y)) + dy;
            const xx = @as(i64, @intCast(x)) + dx;
            if (yy < 0 or xx < 0 or yy >= n or xx >= n) continue;
            if (board[@as(usize, @intCast(yy)) * n + @as(usize, @intCast(xx))] > 0.5) live += 1;
        };
        const alive = board[y * n + x] > 0.5;
        const next = live == 3 or (alive and live == 2);
        target[2 * (y * n + x)] = if (next) 0 else 1;
        target[2 * (y * n + x) + 1] = if (next) 1 else 0;
    };
}

fn galaxy(windings: f32, x: []const f32) f32 {
    const r = @sqrt(x[0] * x[0] + x[1] * x[1]);
    const th = std.math.atan2(x[1], x[0]);
    const bulge = @exp(-r / 0.12);
    // Log spiral: the arm angle grows by 2π·windings from r = 0.05 to 1.
    const b = @log(20.0) / (2 * std.math.pi * windings);
    const phase = th - @log(@max(r, 1e-3) / 0.05) / b;
    const c = 0.5 + 0.5 * @cos(2 * phase); // two arms
    const arm = c * c * c * c * @exp(-r / 0.6) * (1 - @exp(-r / 0.08));
    return bulge + arm;
}

test "summarize: mean, sample deviation and whole over the runs that finished; the first-option share of a set" {
    const outs = [_]Outcome{
        .{ .score = .{ .value = 0.8, .whole = 0.5 }, .secs = 1, .ok = true },
        .{ .score = .{ .value = 0.3 }, .ok = false }, // failed: left out
        .{ .score = .{ .value = 0.9, .whole = 0.7 }, .secs = 3, .ok = true },
        .{ .score = .{ .value = 1.0, .whole = 0.9 }, .secs = 2, .ok = true },
    };
    const s = summarize(&outs);
    try std.testing.expectEqual(3, s.ok);
    try std.testing.expectApproxEqAbs(0.9, s.mean, 1e-12);
    try std.testing.expectApproxEqAbs(0.1, s.sd, 1e-12); // sqrt((0.01 + 0 + 0.01) / 2)
    try std.testing.expectApproxEqAbs(0.7, s.whole, 1e-12);
    try std.testing.expectApproxEqAbs(2, s.secs, 1e-12);
    try std.testing.expect(std.math.isNan(summarize(outs[1..2]).mean));
    // Two test rows, two groups that start past the outputs' start: 3 of the
    // 4 answers are the first option.
    const groups = [_]spec_mod.Group{ .{ .start = 2, .len = 2 }, .{ .start = 4, .len = 2 } };
    var ty = [_]f32{ 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1 };
    var none: [0]f32 = .{};
    const set: Set = .{ .challenge = .{ .kind = .volume, .level = 0, .rows = 1, .test_rows = 2 }, .inputs = 1, .x = &none, .y = &none, .tx = &none, .ty = &ty, .outputs = 6, .groups = @constCast(&groups) };
    try std.testing.expectApproxEqAbs(0.75, firstOptionShare(&set), 1e-12);
}

test "a maze is perfect: every cell open, exactly cells - 1 passages, all connected" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 4, 9 }) |g| {
        const w = try makeMaze(a, g, 3);
        defer a.free(w);
        const px = 2 * g + 1;
        var open: usize = 0;
        for (w) |v| open += @intFromBool(!v);
        // g² cells and g² - 1 knocked-down walls between them.
        try std.testing.expectEqual(2 * g * g - 1, open);
        // The border is wall.
        for (0..px) |i| {
            try std.testing.expect(w[i] and w[(px - 1) * px + i] and w[i * px] and w[i * px + px - 1]);
        }
        // Flood fill from the first cell reaches every open pixel.
        const seen = try a.alloc(bool, px * px);
        defer a.free(seen);
        @memset(seen, false);
        var stack: std.ArrayList(usize) = .empty;
        defer stack.deinit(a);
        try stack.append(a, px + 1);
        seen[px + 1] = true;
        var reached: usize = 1;
        while (stack.pop()) |p| {
            for ([_]usize{ p - 1, p + 1, p - px, p + px }) |q| {
                if (!w[q] and !seen[q]) {
                    seen[q] = true;
                    reached += 1;
                    try stack.append(a, q);
                }
            }
        }
        try std.testing.expectEqual(open, reached);
    }
}

test "life: a blinker turns, a block stays, edges are dead" {
    // 5x5: a horizontal blinker in the middle row turns vertical.
    var b: [25]f32 = @splat(0);
    b[2 * 5 + 1] = 1;
    b[2 * 5 + 2] = 1;
    b[2 * 5 + 3] = 1;
    var t: [50]f32 = undefined;
    lifeStep(5, &b, &t);
    for (0..25) |i| {
        const want_alive = i == 1 * 5 + 2 or i == 2 * 5 + 2 or i == 3 * 5 + 2;
        try std.testing.expectEqual(@as(f32, if (want_alive) 1 else 0), t[2 * i + 1]);
        try std.testing.expectEqual(1 - t[2 * i + 1], t[2 * i]);
    }
    // A 2x2 block in a corner stays (the edge counts as dead, not wrapped).
    var c: [9]f32 = .{ 1, 1, 0, 1, 1, 0, 0, 0, 0 };
    var u: [18]f32 = undefined;
    lifeStep(3, &c, &u);
    for (0..9) |i| try std.testing.expectEqual(c[i], u[2 * i + 1]);
    // The set: a grid, one group per cell.
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .life, .level = 6, .rows = 50, .test_rows = 10 });
    defer s.deinit(a);
    try std.testing.expectEqual(36, s.groups.len);
    try std.testing.expectEqual(72, s.outputs);
    try std.testing.expectEqual(spec_mod.Grid{ .h = 6, .w = 6, .c = 1 }, s.grid.?);
}

test "rules: square equals Life, wind follows rule 110 from the row above, plus ignores diagonals" {
    var prng: std.Random.DefaultPrng = .init(4);
    const r = prng.random();
    var b: [100]f32 = undefined;
    var t1: [200]f32 = undefined;
    var t2: [200]f32 = undefined;
    for (0..20) |_| {
        for (&b) |*v| v.* = if (r.float(f32) < 0.4) 1 else 0;
        ruleStep(rules[0], 10, &b, &t1);
        lifeStep(10, &b, &t2);
        try std.testing.expectEqualSlices(f32, &t2, &t1);
    }
    // Wind: a single live cell above makes the pattern 010 below it (rule
    // 110: on), 001 to its left (on) and 100 to its right (off).
    @memset(&b, 0);
    b[0 * 10 + 5] = 1;
    ruleStep(rules[4], 10, &b, &t1);
    try std.testing.expectEqual(1, t1[2 * (1 * 10 + 5) + 1]);
    try std.testing.expectEqual(1, t1[2 * (1 * 10 + 4) + 1]);
    try std.testing.expectEqual(0, t1[2 * (1 * 10 + 6) + 1]);
    // Plus: two diagonal neighbours do not count, two straight ones do
    // (born with exactly 2).
    @memset(&b, 0);
    b[4 * 10 + 4] = 1;
    b[6 * 10 + 6] = 1;
    ruleStep(rules[1], 10, &b, &t1);
    try std.testing.expectEqual(0, t1[2 * (5 * 10 + 5) + 1]);
    @memset(&b, 0);
    b[4 * 10 + 5] = 1;
    b[6 * 10 + 5] = 1;
    ruleStep(rules[1], 10, &b, &t1);
    try std.testing.expectEqual(1, t1[2 * (5 * 10 + 5) + 1]);
}

test "challenge sets: shapes, one-hot targets, every arm present" {
    const a = std.testing.allocator;
    var s = try make(a, .{ .kind = .spirals, .level = 5, .rows = 500, .test_rows = 100 });
    defer s.deinit(a);
    try std.testing.expectEqual(5, s.outputs);
    var count: [5]usize = @splat(0);
    for (0..500) |i| {
        var sum: f32 = 0;
        for (s.y[i * 5 ..][0..5], 0..) |v, k| {
            sum += v;
            if (v == 1) count[k] += 1;
        }
        try std.testing.expectEqual(1, sum);
        try std.testing.expect(@abs(s.x[2 * i]) <= 1 and @abs(s.x[2 * i + 1]) <= 1);
    }
    for (count) |c| try std.testing.expect(c > 50);
    try std.testing.expectError(error.BadLevel, make(a, .{ .kind = .spirals, .level = 1 }));
    var g = try make(a, .{ .kind = .galaxy, .level = 2, .rows = 100, .test_rows = 10 });
    defer g.deinit(a);
    try std.testing.expectEqual(.mse, std.meta.activeTag(g.loss()));
}

test "random rules: 3 to 8 cells, read exactly their neighbourhood, change boards both ways" {
    var prng: std.Random.DefaultPrng = .init(2);
    const r = prng.random();
    for (0..random_rule_count) |i| {
        const rule = randomRule(@intCast(i));
        const m = rule.mask.?;
        try std.testing.expect(@popCount(m) >= 3 and @popCount(m) <= 8);
        try std.testing.expectEqual(0, (m >> 12) & 1);
        try std.testing.expectEqual(rule.needs(), m | 1 << 12);
        // The centre cell (5, 5) of a 10x10 board: flip each window cell.
        var b: [100]f32 = undefined;
        var t0: [200]f32 = undefined;
        var t1: [200]f32 = undefined;
        var moved_inside = false;
        for (0..40) |_| {
            for (&b) |*v| v.* = if (r.boolean()) 1 else 0;
            ruleStep(rule, 10, &b, &t0);
            for (0..5) |ky| for (0..5) |kx| {
                if (ky == 2 and kx == 2) continue;
                const cell = (3 + ky) * 10 + (3 + kx);
                b[cell] = 1 - b[cell];
                ruleStep(rule, 10, &b, &t1);
                b[cell] = 1 - b[cell];
                const changed = t0[2 * 55] != t1[2 * 55];
                const inside = (m >> @intCast(ky * 5 + kx)) & 1 == 1;
                if (!inside) try std.testing.expect(!changed);
                if (inside and changed) moved_inside = true;
            };
        }
        try std.testing.expect(moved_inside);
    }
    // Deterministic.
    try std.testing.expectEqual(randomRule(7), randomRule(7));
}
