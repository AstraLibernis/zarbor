// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One trainer type over the backends, so a caller writes one code path and
//! lets a measurement (`placement.Trial.choose`, or `zneuro.runner` for many
//! runs) or a flag pick where it runs. `setEvalData` / `evalLoss` score rows
//! where the trainer runs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");
const vk_trainer = @import("vk_trainer.zig");
const vulkan = @import("vulkan.zig");
const eval = @import("eval.zig");

pub const Backend = enum { cpu, vk };

pub const Options = struct {
    backend: Backend,
    /// CPU backend: the pool to run on (borrowed); null = calling thread only.
    pool: ?*cpu.Pool = null,
    /// Vulkan backend: the device (borrowed).
    device: ?*vulkan.Device = null,
    adam: spec_mod.Adam = .{},
    /// All networks start from the same parameters (network 0's), so they
    /// differ only in their learning rates. Off: each starts from its own
    /// seed. A learning-rate sweep needs it on, or it compares starting
    /// points instead of rates (zneuro.sweep found this).
    same_start: bool = false,
};

pub const Trainer = union(Backend) {
    cpu: cpu.Trainer,
    vk: vk_trainer.Trainer,

    /// Network p starts from `spec.initParams(seed + p)` and learns at `lr[p]`.
    pub fn init(gpa: Allocator, io: std.Io, s: Spec, lr: []const f32, seed: u64, opts: Options) !Trainer {
        var t: Trainer = switch (opts.backend) {
            .cpu => .{ .cpu = try .init(gpa, s, lr, seed, opts.adam, opts.pool) },
            .vk => .{ .vk = try .init(gpa, io, opts.device orelse return error.NoDevice, s, lr, seed, opts.adam) },
        };
        if (opts.same_start) {
            errdefer t.deinit();
            switch (t) {
                .cpu => |*b| b.sameStart(),
                .vk => |*b| try b.sameStart(),
            }
        }
        return t;
    }

    pub fn deinit(t: *Trainer) void {
        switch (t.*) {
            inline else => |*b| b.deinit(),
        }
    }

    pub fn spec(t: *const Trainer) Spec {
        return switch (t.*) {
            inline else => |b| b.spec,
        };
    }

    pub fn population(t: *const Trainer) usize {
        return switch (t.*) {
            inline else => |b| b.pop,
        };
    }

    /// New learning rates, one per network, from the next step on (for
    /// schedules). The trainer keeps no record of the old ones.
    pub fn setLr(t: *Trainer, lr: []const f32) !void {
        switch (t.*) {
            .cpu => |*b| {
                std.debug.assert(lr.len == b.pop);
                @memcpy(b.lr, lr);
            },
            .vk => |*b| try b.setLr(lr),
        }
    }

    /// The CPU backend borrows the data; the card copies it.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        switch (t.*) {
            .cpu => |*b| b.setData(x, y, rows),
            .vk => |*b| try b.setData(x, y, rows),
        }
    }

    /// `steps` steps of `batch` rows; `last_loss` gets each network's loss
    /// on the last one (NaN when `steps` is 0: there was no step).
    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) !void {
        if (steps == 0) {
            @memset(last_loss, std.math.nan(f32));
            return;
        }
        switch (t.*) {
            inline else => |*b| try b.train(steps, batch, last_loss),
        }
    }

    /// The rows `evalLoss` scores (held-back rows, say). The CPU backend
    /// borrows them (keep them alive); the card copies them.
    pub fn setEvalData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        std.debug.assert(rows > 0);
        switch (t.*) {
            .cpu => |*b| {
                b.eval_x = x;
                b.eval_y = y;
                b.eval_rows = rows;
            },
            .vk => |*b| try b.setEvalData(x, y, rows),
        }
    }

    /// Every network's mean loss over the `setEvalData` rows (the loss
    /// training minimises, no dropout) into `out` (length P), where the
    /// trainer runs: on the card nothing comes back but one loss per row;
    /// on the CPU the rows are split over the pool. Measured 2026-11-25:
    /// scoring held-back rows on one CPU thread took over half of a card
    /// run's time.
    pub fn evalLoss(t: *Trainer, out: []f32) !void {
        switch (t.*) {
            .cpu => |*b| try cpuEvalLoss(b, out),
            .vk => |*b| try b.evalLoss(out),
        }
    }

    /// Every network's parameters, P blocks of `spec().paramCount()`.
    pub fn readParams(t: *Trainer, out: []f32) !void {
        switch (t.*) {
            .cpu => |*b| @memcpy(out, b.params),
            .vk => |*b| try b.readParams(out),
        }
    }

    /// The trainer's whole learning state: every network's parameters, the
    /// optimiser's two running averages, and its step count. Taking one and
    /// restoring it later puts the trainer back exactly (same next steps),
    /// on either backend. Used for keeping the best point of a run (early
    /// stopping) and for refusing a worse network (a ratchet). Caller owns
    /// the state: `deinit` it.
    pub fn snapshot(t: *Trainer, gpa: Allocator) !State {
        const n = t.population() * t.spec().paramCount();
        var st: State = .{ .params = try gpa.alloc(f32, n), .m = &.{}, .v = &.{}, .step = 0 };
        errdefer gpa.free(st.params);
        st.m = try gpa.alloc(f32, n);
        errdefer gpa.free(st.m);
        st.v = try gpa.alloc(f32, n);
        errdefer gpa.free(st.v);
        try t.save(&st);
        return st;
    }

    /// Overwrites an existing state (same trainer shape) without allocating.
    pub fn save(t: *Trainer, st: *State) !void {
        switch (t.*) {
            .cpu => |*b| {
                @memcpy(st.params, b.params);
                @memcpy(st.m, b.m);
                @memcpy(st.v, b.v);
                st.step = b.t;
            },
            .vk => |*b| try b.saveState(st.params, st.m, st.v, &st.step),
        }
    }

    /// Puts a saved state back.
    pub fn restore(t: *Trainer, st: *const State) !void {
        switch (t.*) {
            .cpu => |*b| {
                @memcpy(b.params, st.params);
                @memcpy(b.m, st.m);
                @memcpy(b.v, st.v);
                b.t = st.step;
            },
            .vk => |*b| try b.restoreState(st.params, st.m, st.v, st.step),
        }
    }
};

/// Pieces each network's scoring rows are cut into, whatever the thread
/// count, so the sum is added in the same order every run.
const eval_pieces = 32;

fn cpuEvalLoss(b: *cpu.Trainer, out: []f32) !void {
    std.debug.assert(out.len == b.pop and b.eval_rows > 0);
    // usize, not the narrow type @min gives with a constant (u6 here):
    // np * pieces in u7 wrapped to 0 tasks at 4 networks in ReleaseFast,
    // so every held-back loss read 0.
    const pieces: usize = @min(eval_pieces, b.eval_rows);
    var sums: [eval_pieces * 64]f64 = undefined;
    // Populations past 64 networks score in groups of 64.
    var p0: usize = 0;
    while (p0 < b.pop) : (p0 += 64) {
        const np: usize = @min(64, b.pop - p0);
        const Ctx = struct {
            b: *cpu.Trainer,
            p0: usize,
            pieces: usize,
            sums: []f64,
            failed: std.atomic.Value(bool) = .init(false),

            fn task(ctx_ptr: *anyopaque, _: usize, start: usize, end: usize) void {
                const c: *@This() = @ptrCast(@alignCast(ctx_ptr));
                for (start..end) |i| c.one(i) catch {
                    c.failed.store(true, .monotonic);
                };
            }
            fn one(c: *@This(), i: usize) !void {
                const tr = c.b;
                const s = tr.spec;
                const p = c.p0 + i / c.pieces;
                const piece = i % c.pieces;
                const r0 = tr.eval_rows * piece / c.pieces;
                const r1 = tr.eval_rows * (piece + 1) / c.pieces;
                const n = r1 - r0;
                // Thread-safe scratch: tasks run on pool workers.
                const mean = try eval.loss(std.heap.smp_allocator, s, tr.params[p * tr.pc ..][0..tr.pc], tr.eval_x[r0 * s.inputs ..][0 .. n * s.inputs], tr.eval_y[r0 * s.outputs() ..][0 .. n * s.outputs()], n);
                c.sums[i] = @as(f64, mean) * @as(f64, @floatFromInt(n));
            }
        };
        var ctx: Ctx = .{ .b = b, .p0 = p0, .pieces = pieces, .sums = sums[0 .. np * pieces] };
        if (b.pool) |pl| pl.parallelFor(np * pieces, &ctx, Ctx.task, 1) else Ctx.task(&ctx, 0, 0, np * pieces);
        if (ctx.failed.load(.monotonic)) return error.OutOfMemory;
        for (0..np) |k| {
            var sum: f64 = 0;
            for (ctx.sums[k * pieces ..][0..pieces]) |v| sum += v;
            out[p0 + k] = @floatCast(sum / @as(f64, @floatFromInt(b.eval_rows)));
        }
    }
}

pub const State = struct {
    params: []f32,
    m: []f32,
    v: []f32,
    step: u32,

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.params);
        gpa.free(st.m);
        gpa.free(st.v);
        st.* = undefined;
    }
};

test "snapshot and restore put the trainer back exactly, on both backends" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 5, .layers = &.{ .{ .width = 9, .act = .relu }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    var x: [30 * 5]f32 = undefined;
    var y: [30 * 2]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(4);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    for ([_]Backend{ .cpu, .vk }) |b| {
        if (b == .vk and dev == null) continue;
        var t: Trainer = try .init(a, std.testing.io, s, &.{ 0.01, 0.03 }, 5, .{ .backend = b, .device = dev });
        defer t.deinit();
        try t.setData(&x, &y, 30);
        var l: [2]f32 = undefined;
        try t.train(3, 10, &l);
        var st = try t.snapshot(a);
        defer st.deinit(a);
        // Two runs of the same 4 steps from the snapshot end identically.
        const n = 2 * s.paramCount();
        const p1 = try a.alloc(f32, n);
        defer a.free(p1);
        const p2 = try a.alloc(f32, n);
        defer a.free(p2);
        try t.train(4, 10, &l);
        try t.readParams(p1);
        try t.restore(&st);
        const back = try a.alloc(f32, n);
        defer a.free(back);
        try t.readParams(back);
        try std.testing.expectEqualSlices(f32, st.params, back);
        try t.train(4, 10, &l);
        try t.readParams(p2);
        try std.testing.expectEqualSlices(f32, p1, p2);
    }
}

test "same_start gives every network the same starting parameters, on both backends" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 5, .act = .tanh }, .{ .width = 2, .act = .identity } }, .loss = .mse };
    const dev = vulkan.Device.init(a) catch return error.SkipZigTest;
    defer dev.deinit(a);
    for ([_]Backend{ .cpu, .vk }) |b| {
        var t: Trainer = try .init(a, std.testing.io, s, &.{ 0.1, 0.2, 0.3 }, 9, .{ .backend = b, .device = dev, .same_start = true });
        defer t.deinit();
        const p = try a.alloc(f32, 3 * s.paramCount());
        defer a.free(p);
        try t.readParams(p);
        const pc = s.paramCount();
        try std.testing.expectEqualSlices(f32, p[0..pc], p[pc .. 2 * pc]);
        try std.testing.expectEqualSlices(f32, p[0..pc], p[2 * pc ..]);
    }
}

test "weight decay and the momentum method: CPU and card match the reference" {
    const a = std.testing.allocator;
    const reference = @import("reference.zig");
    const s: Spec = .{ .inputs = 6, .layers = &.{ .{ .width = 14, .act = .relu }, .{ .width = 9, .act = .elu }, .{ .width = 3, .act = .identity } }, .loss = .mse };
    var x: [36 * 6]f32 = undefined;
    var y: [36 * 3]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(8);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    const cfgs = [_]spec_mod.Adam{
        .{ .weight_decay = 0.05 },
        .{ .method = .momentum, .momentum = 0.8 },
        .{ .method = .momentum, .momentum = 0.9, .weight_decay = 0.02 },
    };
    const lrs = [_]f32{ 0.02, 0.05 };
    const n = 2 * s.paramCount();
    for (cfgs) |cfg| {
        var ref: reference.Trainer = try .init(a, s, &lrs, 6, cfg);
        defer ref.deinit();
        ref.setData(&x, &y, 36);
        var l: [2]f32 = undefined;
        try ref.train(5, 12, &l);
        for ([_]Backend{ .cpu, .vk }) |b| {
            if (b == .vk and dev == null) continue;
            var t: Trainer = try .init(a, std.testing.io, s, &lrs, 6, .{ .backend = b, .device = dev, .adam = cfg });
            defer t.deinit();
            try t.setData(&x, &y, 36);
            try t.train(5, 12, &l);
            const p = try a.alloc(f32, n);
            defer a.free(p);
            try t.readParams(p);
            for (ref.params, p) |r, c| try std.testing.expectApproxEqAbs(r, c, 1e-4 + 1e-3 * @abs(r));
        }
        // Weight decay really pulls toward zero: with no gradient (targets
        // equal to outputs is hard to arrange), compare against decay off.
        if (cfg.weight_decay > 0) {
            var off_cfg = cfg;
            off_cfg.weight_decay = 0;
            var off: reference.Trainer = try .init(a, s, &lrs, 6, off_cfg);
            defer off.deinit();
            off.setData(&x, &y, 36);
            try off.train(5, 12, &l);
            var norm_on: f64 = 0;
            var norm_off: f64 = 0;
            for (ref.params, off.params) |w1, w0| {
                norm_on += w1 * w1;
                norm_off += w0 * w0;
            }
            try std.testing.expect(norm_on < norm_off);
        }
    }
}

test "dropout: CPU at 1, 3 and 16 threads and the card match the reference; off at prediction" {
    const a = std.testing.allocator;
    const reference = @import("reference.zig");
    // Three hidden layers (the mask enters forward and every delta below
    // the top), odd widths, a batch of three CPU chunks (the last partial)
    // that wraps around the data.
    const s: Spec = .{ .inputs = 7, .layers = &.{ .{ .width = 21, .act = .relu }, .{ .width = 13, .act = .tanh }, .{ .width = 11, .act = .sigmoid }, .{ .width = 3, .act = .identity } }, .loss = .mse };
    const rows = 50;
    const batch = 37;
    var x: [rows * 7]f32 = undefined;
    var y: [rows * 3]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(12);
    for (&x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (&y) |*v| v.* = prng.random().float(f32);
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    const lrs = [_]f32{ 0.01, 0.004 };
    const n = 2 * s.paramCount();
    for ([_]f32{ 0.25, 0.6 }) |rate| {
        const cfg: spec_mod.Adam = .{ .dropout = rate };
        var ref: reference.Trainer = try .init(a, s, &lrs, 3, cfg);
        defer ref.deinit();
        ref.setData(&x, &y, rows);
        var l: [2]f32 = undefined;
        try ref.train(4, batch, &l);
        // Dropout changed the training (against the same run without it).
        var plain: reference.Trainer = try .init(a, s, &lrs, 3, .{});
        defer plain.deinit();
        plain.setData(&x, &y, rows);
        try plain.train(4, batch, &l);
        try std.testing.expect(!std.mem.eql(f32, ref.params, plain.params));

        const p = try a.alloc(f32, n);
        defer a.free(p);
        for ([_]u32{ 1, 3, 16, 0 }) |threads| {
            const b: Backend = if (threads == 0) .vk else .cpu;
            if (b == .vk and dev == null) continue;
            const pool: ?*cpu.Pool = if (b == .cpu) try cpu.Pool.init(a, threads) else null;
            defer if (pool) |pl| pl.deinit();
            var t: Trainer = try .init(a, std.testing.io, s, &lrs, 3, .{ .backend = b, .device = dev, .pool = pool, .adam = cfg });
            defer t.deinit();
            try t.setData(&x, &y, rows);
            try t.train(4, batch, &l);
            try t.readParams(p);
            for (ref.params, p) |r, c| try std.testing.expectApproxEqAbs(r, c, 1e-4 + 1e-3 * @abs(r));
        }
        // Prediction ignores dropout: it is the plain forward pass.
        var out: [3]f32 = undefined;
        ref.predict(0, x[0..7], 1, &out);
        var acts: [s.totalWidth()]f32 = undefined;
        var want: [3]f32 = undefined;
        cpu.forward(s, ref.params[0..s.paramCount()], x[0..7], 1, &want, &acts);
        // Sum order differs (the CPU's vector dot): a few units in the last
        // place, where dropping a unit would move outputs far more.
        for (want, out) |w, o| try std.testing.expectApproxEqAbs(w, o, 1e-5);
    }
    try std.testing.expectError(error.BadDropout, Trainer.init(a, std.testing.io, s, &lrs, 3, .{ .backend = .cpu, .adam = .{ .dropout = 1 } }));
}

test "both backends through one type agree after a few steps" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 7, .layers = &.{ .{ .width = 12, .act = .tanh }, .{ .width = 3, .act = .identity } }, .loss = .mse };
    var x: [40 * 7]f32 = undefined;
    var y: [40 * 3]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(2);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&y) |*v| v.* = prng.random().float(f32);
    const dev = vulkan.Device.init(a) catch return error.SkipZigTest;
    defer dev.deinit(a);
    var params: [2][]f32 = undefined;
    for ([_]Backend{ .cpu, .vk }, 0..) |b, i| {
        var t: Trainer = try .init(a, std.testing.io, s, &.{ 0.01, 0.02 }, 3, .{ .backend = b, .device = dev });
        defer t.deinit();
        try t.setData(&x, &y, 40);
        var l: [2]f32 = undefined;
        try t.train(4, 16, &l);
        params[i] = try a.alloc(f32, 2 * s.paramCount());
        try t.readParams(params[i]);
    }
    defer for (params) |p| a.free(p);
    for (params[0], params[1]) |c, g| try std.testing.expectApproxEqAbs(c, g, 1e-4 + 1e-3 * @abs(c));
}
