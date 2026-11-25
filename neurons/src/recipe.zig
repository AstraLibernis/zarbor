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
    var enc = try data.Encoding.fit(gpa, n_in, r.fourier, raw, rows);
    errdefer enc.deinit(gpa);
    const x = try enc.applyAll(gpa, raw, rows);
    errdefer gpa.free(x);
    const ys = try gpa.dupe(f32, y[0 .. rows * n_out]);
    errdefer gpa.free(ys);
    const layers = try gpa.alloc(spec_mod.Layer, r.layers.len + 1);
    errdefer gpa.free(layers);
    for (r.layers, 0..) |w, i| layers[i] = .{ .width = w, .act = r.act };
    layers[r.layers.len] = .{ .width = n_out, .act = .identity };
    const s: Spec = .{ .inputs = enc.width(), .layers = layers, .loss = loss };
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
