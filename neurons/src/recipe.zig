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
    /// Any mask over the block_k x block_k window instead of a named shape
    /// (e.g. one read off a trained block with conv.maskFrom).
    block_mask: ?u64 = null,
};

pub const Where = struct {
    backend: trainer_mod.Backend = .cpu,
    /// CPU: borrowed pool (null: calling thread only).
    pool: ?*cpu.Pool = null,
    /// Vulkan: borrowed device.
    device: ?*vulkan.Device = null,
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

    pub fn deinit(t: *Trained, gpa: Allocator) void {
        t.encoding.deinit(gpa);
        for ([_][]f32{ t.params, t.x, t.y }) |b| gpa.free(b);
        gpa.free(t.layers);
        t.* = undefined;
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

/// Trains on `rows` rows: `raw` is `n_in` wide, `y` is `n_out` wide. The
/// inputs and targets are copied (the caller's stay as they are).
pub fn train(gpa: Allocator, io: std.Io, r: Recipe, loss: spec_mod.Loss, raw: []const f32, y: []const f32, n_in: u32, n_out: u32, rows: usize, where: Where) !Trained {
    std.debug.assert(raw.len >= rows * n_in and y.len >= rows * n_out);
    if (r.ensemble == 0 or !(r.holdout >= 0 and r.holdout < 1)) return error.BadValue;
    if (r.blocks.len > 0 and r.grid == null) return error.BlocksNeedGrid;
    // Fourier bands would scatter a grid's cells: one or the other.
    if (r.grid != null and r.fourier > 0) return error.FourierOnGrid;
    var enc = try data.Encoding.fit(gpa, n_in, r.fourier, raw, rows);
    errdefer enc.deinit(gpa);
    const x = try enc.applyAll(gpa, raw, rows);
    errdefer gpa.free(x);
    const ys = try gpa.dupe(f32, y[0 .. rows * n_out]);
    errdefer gpa.free(ys);
    const layers = try gpa.alloc(spec_mod.Layer, r.blocks.len + r.layers.len + 1);
    errdefer gpa.free(layers);
    if (r.block_k % 2 == 0 or r.block_k > 7) return error.BadBlockSize;
    for (r.blocks, 0..) |ch, i| {
        var cv = r.block_patch.conv(ch, r.block_k / 2);
        if (r.block_mask) |m| cv.mask = m;
        layers[i] = .convWith(r.grid.?, cv, r.act);
    }
    for (r.layers, r.blocks.len..) |w, i| layers[i] = .{ .width = w, .act = r.act };
    const cells = if (r.grid) |g| g.h * g.w else 0;
    layers[layers.len - 1] = if (r.blocks.len > 0 and r.layers.len == 0 and n_out % cells == 0)
        .convOn(r.grid.?, n_out / cells, 1, .identity)
    else
        .{ .width = n_out, .act = .identity };
    const s: Spec = .{ .inputs = enc.width(), .grid = r.grid, .layers = layers, .loss = loss };
    try s.validate();

    const lrs = try gpa.alloc(f32, r.ensemble);
    defer gpa.free(lrs);
    @memset(lrs, r.lr);
    var t: trainer_mod.Trainer = try .init(gpa, io, s, lrs, r.seed, .{ .backend = where.backend, .pool = where.pool, .device = where.device, .adam = r.optimizer });
    defer t.deinit();
    const t0 = std.Io.Clock.awake.now(io);
    const rep = try fit_mod.fit(gpa, &t, x, ys, rows, .{
        .steps = r.steps,
        .batch = r.batch,
        .shuffle = r.shuffle,
        .seed = r.seed,
        .holdout = r.holdout,
        .check_every = r.check_every,
        .patience = r.patience,
        .keep_best = r.keep_best,
        .schedule = r.schedule,
        .lr = lrs,
    });
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const params = try gpa.alloc(f32, r.ensemble * s.paramCount());
    errdefer gpa.free(params);
    try t.readParams(params);
    return .{ .encoding = enc, .spec = s, .layers = layers, .params = params, .networks = r.ensemble, .report = rep, .secs = secs, .x = x, .y = ys, .rows = rows, .holdout = r.holdout };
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
    }
}
