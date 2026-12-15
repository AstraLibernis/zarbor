// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The one way to train, as a library call: raw rows in, a trained model
//! out. Encode the inputs (`data.Encoding`), build the network, train with
//! `fit` (shuffle, held-back part, early stopping, best point kept), keep
//! everything needed to predict. `zneuro train`, `zneuro challenge` and the
//! experiments all go through here, so a lesson learned once is applied
//! everywhere. Only the data, the targets and these settings change.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const data = @import("data.zig");
const fit_mod = @import("fit.zig");
const trainer_mod = @import("trainer.zig");
const eval = @import("eval.zig");
const cpu = @import("cpu.zig");
const vulkan = @import("vulkan.zig");

pub const Recipe = struct {
    /// Hidden layer widths.
    layers: []const u32 = &.{ 64, 64 },
    act: spec_mod.Activation = .relu,
    lr: f32 = 0.003,
    batch: usize = 32,
    steps: usize = 20000,
    seed: u64 = 1,
    holdout: f32 = 0.1,
    check_every: usize = 100,
    patience: u8 = (fit_mod.Options{ .steps = 0 }).patience,
    keep_best: bool = true,
    shuffle: bool = true,
    /// Networks from different starts; predictions average them.
    ensemble: usize = 1,
    /// Independent runs trained side by side as one population (not with
    /// `ensemble`): run p starts from seed + p, stops on its own patience
    /// and keeps its own best point; `Trained.member(p)` is run p alone.
    /// Run p gives the same result as a lone run with `seed` + p and
    /// `shuffle_seed` = seed (fit `independent`, tested exactly), so
    /// grouping runs only changes how fast they go: one big step fills the
    /// card (docs/archive/PLAN-2026-11-30.md "What fills the card").
    runs: usize = 1,
    /// The shuffle and held-back split's seed (null: `seed`). Lets a lone
    /// run match run p of a population.
    shuffle_seed: ?u64 = null,
    optimizer: spec_mod.Adam = .{},
    schedule: fit_mod.Schedule = .constant,
    /// `data.Encoding` bands (0: raw inputs).
    fourier: u32 = 0,
    /// The inputs as a grid: needed by `blocks`.
    grid: ?spec_mod.Grid = null,
    /// Conv layers ("blocks") before the dense ones: channels of each, on
    /// the input grid. With no dense `layers` and outputs that are a whole
    /// number per cell, the output layer is a 1x1 block too (an answer per
    /// cell); otherwise a dense one.
    blocks: []const u32 = &.{},
    /// Patch side of every block.
    block_k: u32 = 3,
    /// Patch shape of every block (reach = block_k / 2): the square sees
    /// the whole window; plus, x, diamond, star, above and upper_half see
    /// part of it (spec.Patch).
    block_patch: spec_mod.Patch = .square,
    /// A 3D shape instead (spec.Solid: cube, faces, edges, corners, star,
    /// ball, slab, column): the window is block_k deep as well, for grids
    /// with depth. Up to block_k 5 (7 for the whole cube).
    block_solid: ?spec_mod.Solid = null,
    /// Any mask over the window instead of a named shape (e.g. one read
    /// off a trained block with conv.maskFrom).
    block_mask: ?spec_mod.Mask = null,
    /// False: every block locally connected (each cell its own weights,
    /// `spec.Conv.shared`); CPU only.
    block_shared: bool = true,
    /// Every block also reads a hub: the average of every cell of the grid
    /// below (spec.Conv.hub). Reference, CPU and card.
    block_hub: bool = false,
    /// With `block_hub`: only the first N blocks read a hub (0: every block). A hub over the
    /// inputs is an exact sum over the cells that are there (padding inputs are zero); over a
    /// hidden layer, padding cells' outputs are not zero and enter the average.
    hub_blocks: u32 = 0,
};

pub const Where = struct {
    backend: trainer_mod.Backend = .cpu,
    /// CPU: borrowed pool (null: calling thread only).
    pool: ?*cpu.Pool = null,
    /// Vulkan: borrowed device.
    device: ?*vulkan.Device = null,
    /// Set from another thread to stop training (train returns
    /// error.Canceled; fit `cancel`).
    cancel: ?*const std.atomic.Value(bool) = null,
    /// Set to the steps done as training goes (fit `progress`).
    progress: ?*std.atomic.Value(u64) = null,
};

pub const Trained = struct {
    encoding: data.Encoding,
    /// Its layers are owned here; its loss groups are the caller's (they
    /// must outlive this).
    spec: Spec,
    layers: []spec_mod.Layer,
    /// `networks` blocks of `spec.paramCount()`.
    params: []f32,
    networks: usize,
    report: fit_mod.Report,
    secs: f64,
    /// The encoded rows in the order training used them (shuffled), so
    /// `held()` is exactly the part training watched.
    x: []f32,
    y: []f32,
    rows: usize,
    holdout: f32,
    /// Row i of `x` is row `order[i]` of the rows given to `train` (owned; empty for a copy
    /// without training rows). The held-back rows are the last ones: their own rows are
    /// `order[rows - held ..]`.
    order: []u32 = &.{},
    /// Each network's best step (owned; all equal unless `Recipe.runs`).
    best_steps: []usize = &.{},
    /// Trained with `Recipe.runs`: the networks are separate runs, so use
    /// `member(p)`, not `predict` (which averages them).
    independent: bool = false,
    /// A `member` view: it borrows its parent's memory, never deinit it.
    borrowed: bool = false,

    pub fn deinit(t: *Trained, gpa: Allocator) void {
        std.debug.assert(!t.borrowed);
        t.encoding.deinit(gpa);
        for ([_][]f32{ t.params, t.x, t.y }) |b| gpa.free(b);
        gpa.free(t.layers);
        gpa.free(t.best_steps);
        gpa.free(t.order);
        t.* = undefined;
    }

    /// Network p alone, as if trained by itself: a view into this one
    /// (borrowed: valid while `t` lives; do not deinit it). Its report's
    /// best step is its own.
    pub fn member(t: *const Trained, p: usize) Trained {
        std.debug.assert(p < t.networks);
        const pc = t.spec.paramCount();
        var v = t.*;
        v.params = t.params[p * pc ..][0..pc];
        v.networks = 1;
        v.independent = false;
        v.borrowed = true;
        v.best_steps = t.best_steps[p..][0..1];
        v.report.best_step = t.best_steps[p];
        return v;
    }

    /// The held-back rows (encoded).
    pub fn held(t: *const Trained) data.Split {
        return data.split(t.x, t.y, t.spec.inputs, t.spec.outputs(), t.rows, t.holdout);
    }

    /// The same network on another grid size: every layer must be a block
    /// (a wall's weights are tied to its size; a block's are not, so a rule
    /// learned on small boards runs on any). The copy has no training rows.
    /// Caller deinits.
    pub fn regrid(t: *const Trained, gpa: Allocator, g: spec_mod.Grid) !Trained {
        const old = t.spec.grid orelse return error.NoGrid;
        if (g.c != old.c) return error.ChannelsDiffer;
        if (t.encoding.fourier != 0) return error.FourierOnGrid;
        for (t.spec.layers) |l| if (l.conv == null) return error.WallsFixTheSize;
        const layers = try gpa.alloc(spec_mod.Layer, t.spec.layers.len);
        errdefer gpa.free(layers);
        for (layers, t.spec.layers) |*n, l| n.* = .convWith(g, l.conv.?, l.act);
        const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = layers, .loss = t.spec.loss };
        std.debug.assert(s.paramCount() == t.spec.paramCount());
        const params = try gpa.dupe(f32, t.params);
        errdefer gpa.free(params);
        return .{ .encoding = .identity(g.size()), .spec = s, .layers = layers, .params = params, .networks = t.networks, .report = t.report, .secs = 0, .x = &.{}, .y = &.{}, .rows = 0, .holdout = 0 };
    }

    /// The ensemble's averaged answer for `rows` raw rows, into `out`.
    pub fn predict(t: *const Trained, gpa: Allocator, raw: []const f32, rows: usize, out: []f32) Allocator.Error!void {
        const x = try t.encoding.applyAll(gpa, raw, rows);
        defer gpa.free(x);
        try eval.predictMean(gpa, t.spec, t.params, x, rows, out);
    }
};

/// The network `train` builds for this recipe on `n_in` raw inputs and
/// `n_out` targets (validated). Its layers are allocated: the caller frees
/// `spec.layers` (`@constCast`). Placement trials build the same network.
pub fn specFor(gpa: Allocator, r: Recipe, loss: spec_mod.Loss, n_in: u32, n_out: u32) !Spec {
    if (r.blocks.len > 0 and r.grid == null) return error.BlocksNeedGrid;
    if (r.block_k % 2 == 0 or r.block_k > 7) return error.BadBlockSize;
    // Named solids go to reach 2 (5 x 5 x 5 fits the mask); the whole cube needs none.
    if (r.block_solid) |sd| if (sd != .cube and r.block_k > 5) return error.BadBlockSize;
    // Before the layers below multiply the grid's sides.
    if (r.grid) |g| try g.check();
    const inputs = std.math.mul(u32, n_in, 1 + 2 * r.fourier) catch return error.TooWide;
    const layers = try gpa.alloc(spec_mod.Layer, r.blocks.len + r.layers.len + 1);
    errdefer gpa.free(layers);
    for (r.blocks, 0..) |ch, i| {
        var cv = if (r.block_solid) |sd|
            (if (r.block_k == 1) spec_mod.Conv{ .channels = ch, .k = 1, .kd = 1 } else sd.conv(ch, r.block_k / 2))
        else
            r.block_patch.conv(ch, r.block_k / 2);
        if (r.block_mask) |m| cv.mask = m;
        cv.shared = r.block_shared;
        cv.hub = r.block_hub and (r.hub_blocks == 0 or i < r.hub_blocks);
        layers[i] = .convWith(r.grid.?, cv, r.act);
    }
    for (r.layers, r.blocks.len..) |w, i| layers[i] = .{ .width = w, .act = r.act };
    const cells = if (r.grid) |g| g.cells() else 0;
    layers[layers.len - 1] = if (r.blocks.len > 0 and r.layers.len == 0 and n_out % cells == 0)
        .convOn(r.grid.?, n_out / cells, 1, .identity)
    else
        .{ .width = n_out, .act = .identity };
    // Encoding.width without the data: each column, plus sin and cos per band.
    const s: Spec = .{ .inputs = inputs, .grid = r.grid, .layers = layers, .loss = loss };
    try s.validate();
    return s;
}

/// Trains on `rows` rows: `raw` is `n_in` wide, `y` is `n_out` wide. The
/// inputs and targets are copied (the caller's stay as they are).
pub fn train(gpa: Allocator, io: std.Io, r: Recipe, loss: spec_mod.Loss, raw: []const f32, y: []const f32, n_in: u32, n_out: u32, rows: usize, where: Where) !Trained {
    std.debug.assert(raw.len >= rows * n_in and y.len >= rows * n_out);
    if (r.ensemble == 0 or r.runs == 0 or r.steps == 0 or !(r.holdout >= 0 and r.holdout < 1)) return error.BadValue;
    // Written so NaN fails (a NaN rate trained to NaN and saved the model).
    if (!(r.lr > 0 and std.math.isFinite(r.lr))) return error.BadValue;
    try r.optimizer.check();
    if (r.runs > 1 and r.ensemble > 1) return error.RunsAndEnsemble;
    const nets = @max(r.ensemble, r.runs);
    // Fourier bands would scatter a grid's cells: one or the other.
    if (r.grid != null and r.fourier > 0) return error.FourierOnGrid;
    // Shuffled and split here, not in fit, so the Fourier ranges come from
    // the training part only (they were measured on every row, the
    // held-back ones included). The same seed and generator as fit's
    // shuffle: the rows land in the same order as before.
    const raw_s = try gpa.dupe(f32, raw[0 .. rows * n_in]);
    defer gpa.free(raw_s);
    const ys = try gpa.dupe(f32, y[0 .. rows * n_out]);
    errdefer gpa.free(ys);
    const order = try gpa.alloc(u32, rows);
    errdefer gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    if (r.shuffle) {
        var prng: std.Random.DefaultPrng = .init(r.shuffle_seed orelse r.seed);
        data.shuffle(prng.random(), raw_s, ys, n_in, n_out, rows);
        // The same generator again: the order the rows were shuffled into.
        var again: std.Random.DefaultPrng = .init(r.shuffle_seed orelse r.seed);
        data.shuffleIndex(again.random(), order);
    }
    const part = data.split(raw_s, ys, n_in, n_out, rows, r.holdout);
    var enc = try data.Encoding.fit(gpa, n_in, r.fourier, part.train_x, part.train_rows);
    errdefer enc.deinit(gpa);
    const x = try enc.applyAll(gpa, raw_s, rows);
    errdefer gpa.free(x);
    const s = try specFor(gpa, r, loss, n_in, n_out);
    const layers = @constCast(s.layers);
    errdefer gpa.free(layers);

    const lrs = try gpa.alloc(f32, nets);
    defer gpa.free(lrs);
    @memset(lrs, r.lr);
    var t: trainer_mod.Trainer = try .init(gpa, io, s, lrs, r.seed, .{ .backend = where.backend, .pool = where.pool, .device = where.device, .adam = r.optimizer });
    defer t.deinit();
    const best_steps = try gpa.alloc(usize, nets);
    errdefer gpa.free(best_steps);
    const t0 = std.Io.Clock.awake.now(io);
    const rep = try fit_mod.fit(gpa, &t, x, ys, rows, .{
        .steps = r.steps,
        .batch = r.batch,
        .shuffle = false, // done above
        .holdout = r.holdout,
        .check_every = r.check_every,
        .patience = r.patience,
        .keep_best = r.keep_best,
        .schedule = r.schedule,
        .lr = lrs,
        .independent = r.runs > 1,
        .best_steps = if (r.runs > 1) best_steps else null,
        .cancel = where.cancel,
        .progress = where.progress,
    });
    // Without independent runs (or without a held-back part) every network
    // shares the report's best step.
    if (r.runs == 1 or r.holdout == 0) @memset(best_steps, rep.best_step);
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const params = try gpa.alloc(f32, nets * s.paramCount());
    errdefer gpa.free(params);
    try t.readParams(params);
    return .{ .encoding = enc, .spec = s, .layers = layers, .params = params, .networks = nets, .report = rep, .secs = secs, .x = x, .y = ys, .rows = rows, .holdout = r.holdout, .order = order, .best_steps = best_steps, .independent = r.runs > 1 };
}

test "recipe: trains, keeps the caller's rows, predicts through its encoding" {
    const a = std.testing.allocator;
    // y = x0 * x1 on a grid: smooth, learnable.
    const rows = 400;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    for (0..rows) |i| {
        x[2 * i] = @as(f32, @floatFromInt(i % 20)) / 10 - 1;
        x[2 * i + 1] = @as(f32, @floatFromInt(i / 20)) / 10 - 1;
        y[i] = x[2 * i] * x[2 * i + 1];
    }
    const keep = x;
    for ([_]u32{ 0, 3 }) |bands| {
        var tr = try train(a, std.testing.io, .{ .layers = &.{ 32, 32 }, .steps = 3000, .fourier = bands }, .mse, &x, &y, 2, 1, rows, .{});
        defer tr.deinit(a);
        try std.testing.expectEqualSlices(f32, &keep, &x);
        try std.testing.expectEqual(2 * (1 + 2 * bands), tr.spec.inputs);
        var p: [rows]f32 = undefined;
        try tr.predict(a, &x, rows, &p);
        var se: f32 = 0;
        for (p, y) |pi, yi| se += (pi - yi) * (pi - yi);
        try std.testing.expect(se / rows < 0.01);
        try std.testing.expect(tr.held().held_rows == 40);
        // `order` names each training-order row's own row.
        for (tr.order, 0..) |o, i| try std.testing.expectEqual(y[o], tr.y[i]);
    }
}

test "runs: member p of a population is exactly the lone run with seed + p" {
    const a = std.testing.allocator;
    const rows = 200;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(11);
    for (0..rows) |i| {
        x[2 * i] = prng.random().float(f32) * 2 - 1;
        x[2 * i + 1] = prng.random().float(f32) * 2 - 1;
        y[i] = x[2 * i] * x[2 * i + 1] + 0.3 * (prng.random().float(f32) - 0.5);
    }
    const base: Recipe = .{ .layers = &.{ 24, 24 }, .steps = 4000, .batch = 16, .check_every = 50, .patience = 3, .holdout = 0.2, .seed = 40, .lr = 0.01 };
    var all_r = base;
    all_r.runs = 3;
    var all = try train(a, std.testing.io, all_r, .mse, &x, &y, 2, 1, rows, .{});
    defer all.deinit(a);
    try std.testing.expect(all.independent and all.networks == 3);
    var differ = false;
    for (0..3) |p| {
        var one_r = base;
        one_r.seed = base.seed + p;
        one_r.shuffle_seed = base.seed;
        var one = try train(a, std.testing.io, one_r, .mse, &x, &y, 2, 1, rows, .{});
        defer one.deinit(a);
        const m = all.member(p);
        try std.testing.expectEqualSlices(f32, one.params, m.params);
        try std.testing.expectEqual(one.report.best_step, m.report.best_step);
        if (m.report.best_step != all.member(0).report.best_step) differ = true;
        // The view predicts like the lone run.
        var p1: [rows]f32 = undefined;
        var p2: [rows]f32 = undefined;
        try one.predict(a, &x, rows, &p1);
        try m.predict(a, &x, rows, &p2);
        try std.testing.expectEqualSlices(f32, &p1, &p2);
    }
    // The runs really were separate: they stopped at different steps.
    try std.testing.expect(differ);
    try std.testing.expectError(error.RunsAndEnsemble, train(a, std.testing.io, .{ .runs = 2, .ensemble = 2 }, .mse, &x, &y, 2, 1, rows, .{}));
}

test "hub_blocks: the hub on the first N blocks only; 0 keeps it on every block" {
    const a = std.testing.allocator;
    const g: spec_mod.Grid = .{ .h = 1, .w = 4, .c = 3 };
    for ([_]struct { n: u32, want: [3]bool }{
        .{ .n = 0, .want = .{ true, true, true } },
        .{ .n = 1, .want = .{ true, false, false } },
        .{ .n = 2, .want = .{ true, true, false } },
    }) |case| {
        const s = try specFor(a, .{ .grid = g, .blocks = &.{ 5, 5, 5 }, .layers = &.{}, .block_k = 1, .block_hub = true, .hub_blocks = case.n }, .mse, 12, 4);
        defer a.free(s.layers);
        for (case.want, 0..) |want, i| try std.testing.expectEqual(want, s.layers[i].conv.?.hub);
    }
}
