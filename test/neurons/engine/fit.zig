// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/fit.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Trainer = @import("zneuro").trainer.Trainer;
const data = @import("zneuro").data;
const eval = @import("zneuro").eval;
const test_imports = @import("zneuro");
const Options = @import("zneuro").fit.Options;
const Schedule = @import("zneuro").fit.Schedule;
const fit = @import("zneuro").fit.fit;

test "early stopping stops when held-back error turns up, and keep_best ends at the best point" {
    const a = std.testing.allocator;
    const zn = test_imports;
    // Few noisy rows and a big network: it over-learns quickly.
    const s: zn.Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 64, .act = .relu }, .{ .width = 64, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 60;
    var x: [rows * 4]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    for (0..rows) |i| {
        for (0..4) |k| x[i * 4 + k] = r.float(f32) * 2 - 1;
        // A simple rule plus a lot of noise.
        y[i] = x[i * 4] + (r.float(f32) - 0.5) * 2;
    }
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.01}, 1, .{ .backend = .cpu });
    defer t.deinit();
    const rep = try fit(a, &t, &x, &y, rows, .{ .steps = 20000, .batch = 16, .holdout = 0.3, .check_every = 50, .patience = 3 });
    try std.testing.expect(rep.stopped_early);
    try std.testing.expect(rep.steps < 20000);
    try std.testing.expect(rep.best_step < rep.steps);
    // Ended at the best point: the held-back loss now equals the best seen.
    const sp = data.split(&x, &y, 4, 1, rows, 0.3);
    const p = try a.alloc(f32, s.paramCount());
    defer a.free(p);
    try t.readParams(p);
    const held_now = try eval.loss(a, s, p, sp.held_x, sp.held_y, sp.held_rows);
    try std.testing.expectApproxEqAbs(rep.held_loss, held_now, 1e-5);
}

test "settings that would train nothing or never stop are refused" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x: [20 * 2]f32 = @splat(0.5);
    var y: [20]f32 = @splat(0.25);
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.01}, 1, .{ .backend = .cpu });
    defer t.deinit();
    const lr = [_]f32{0.01};
    // check_every 0 with a schedule and no held-back part looped forever.
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .check_every = 0, .schedule = .{ .cosine = .{} }, .lr = &lr }));
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .holdout = 0.2, .patience = 0 }));
    try std.testing.expectError(error.BadValue, fit(a, &t, &x, &y, 20, .{ .steps = 100, .batch = 0 }));
    // No step: no loss to report (it used to be whatever the buffer held).
    var last: [1]f32 = .{0};
    try t.train(0, 8, &last);
    try std.testing.expect(std.math.isNan(last[0]));
}

test "schedules: step halves on time, cosine goes from full to the floor" {
    const st: Schedule = .{ .step = .{ .every = 100, .factor = 0.5 } };
    try std.testing.expectEqual(1.0, st.factor(99, 1000));
    try std.testing.expectEqual(0.5, st.factor(100, 1000));
    try std.testing.expectEqual(0.25, st.factor(250, 1000));
    const co: Schedule = .{ .cosine = .{ .min_frac = 0.1 } };
    try std.testing.expectApproxEqAbs(1.0, co.factor(0, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(0.55, co.factor(500, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(0.1, co.factor(1000, 1000), 1e-6);
}

test "fit applies the schedule to the trainer's rates" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 6, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y = [_]f32{ 0, 1, 1, 0 };
    const base = [_]f32{ 0.04, 0.02 };
    var t: Trainer = try .init(a, std.testing.io, s, &base, 3, .{ .backend = .cpu });
    defer t.deinit();
    // Last chunk starts at step 900 of 1000: cosine there is 0.0245 of full.
    _ = try fit(a, &t, &x, &y, 4, .{ .steps = 1000, .batch = 4, .check_every = 100, .schedule = .{ .cosine = .{} }, .lr = &base });
    const f = (Schedule{ .cosine = .{} }).factor(900, 1000);
    try std.testing.expectApproxEqAbs(0.04 * f, t.cpu.lr[0], 1e-7);
    try std.testing.expectApproxEqAbs(0.02 * f, t.cpu.lr[1], 1e-7);
    // A schedule without the starting rates is refused.
    try std.testing.expectError(error.ScheduleNeedsLr, fit(a, &t, &x, &y, 4, .{ .steps = 10, .schedule = .{ .cosine = .{} } }));
}

test "without a holdout, fit trains every step" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const s: zn.Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 8, .act = .tanh }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    var x = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y = [_]f32{ 0, 1, 1, 0 };
    var t: Trainer = try .init(a, std.testing.io, s, &.{0.02}, 3, .{ .backend = .cpu });
    defer t.deinit();
    const rep = try fit(a, &t, &x, &y, 4, .{ .steps = 300, .batch = 4 });
    try std.testing.expectEqual(300, rep.steps);
    try std.testing.expect(!rep.stopped_early);
}

test "independent: each network of a population ends exactly where it would alone (CPU and card)" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const vulkan = @import("zneuro").vulkan;
    // Few noisy rows: networks over-learn and stop at different checks.
    const s: zn.Spec = .{ .inputs = 4, .layers = &.{ .{ .width = 32, .act = .relu }, .{ .width = 32, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 80;
    var x0: [rows * 4]f32 = undefined;
    var y0: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(9);
    const r = prng.random();
    for (0..rows) |i| {
        for (0..4) |k| x0[i * 4 + k] = r.float(f32) * 2 - 1;
        y0[i] = x0[i * 4] * x0[i * 4 + 1] + (r.float(f32) - 0.5);
    }
    const lrs = [_]f32{ 0.03, 0.01, 0.002 };
    const pc = s.paramCount();
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    // keep_best off too: then a stopped network must stay where it stopped
    // (frozen) while the others go on; with it on, the end restores each
    // network's best and would hide a missing freeze.
    for ([_]zn.trainer.Backend{ .cpu, .vk }) |be| for ([_]bool{ true, false }) |keep| {
        if (be == .vk and dev == null) continue;
        const opts: Options = .{ .steps = 6000, .batch = 16, .holdout = 0.25, .check_every = 40, .patience = 4, .seed = 3, .independent = true, .lr = &lrs, .keep_best = keep };
        var x = x0;
        var y = y0;
        var all: Trainer = try .init(a, std.testing.io, s, &lrs, 20, .{ .backend = be, .device = dev });
        defer all.deinit();
        var steps: [3]usize = undefined;
        var held: [3]f32 = undefined;
        var o = opts;
        o.best_steps = &steps;
        o.held_losses = &held;
        const rep = try fit(a, &all, &x, &y, rows, o);
        const got = try a.alloc(f32, 3 * pc);
        defer a.free(got);
        try all.readParams(got);
        // They stopped at different points, all before the cap.
        try std.testing.expect(rep.stopped_early);
        try std.testing.expect(steps[0] != steps[2]);
        for (lrs, 0..) |lr, p| {
            var xa = x0;
            var ya = y0;
            var one: Trainer = try .init(a, std.testing.io, s, &.{lr}, 20 + p, .{ .backend = be, .device = dev });
            defer one.deinit();
            var oo = opts;
            oo.independent = false;
            oo.lr = null;
            const r1 = try fit(a, &one, &xa, &ya, rows, oo);
            const want = try a.alloc(f32, pc);
            defer a.free(want);
            try one.readParams(want);
            try std.testing.expectEqual(r1.best_step, steps[p]);
            try std.testing.expectEqual(r1.held_loss, held[p]);
            try std.testing.expectEqualSlices(f32, want, got[p * pc ..][0..pc]);
        }
    };
}

test "evalLoss equals eval.loss: CPU at 1, 3 and 16 threads and the card, walls and blocks" {
    const a = std.testing.allocator;
    const zn = test_imports;
    const vulkan = @import("zneuro").vulkan;
    const cpu = @import("zneuro").cpu;
    const g: zn.spec.Grid = .{ .h = 5, .w = 6, .c = 2 };
    const specs = [_]zn.Spec{
        .{ .inputs = 7, .layers = &.{ .{ .width = 19, .act = .tanh }, .{ .width = 3, .act = .identity } }, .loss = .mse },
        .{ .inputs = g.size(), .grid = g, .layers = &.{ .convOn(g, 4, 3, .relu), .convOn(g, 2, 1, .identity) }, .loss = .mse },
    };
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    const rows = 101;
    for (specs) |s| {
        const x = try a.alloc(f32, rows * s.inputs);
        defer a.free(x);
        const y = try a.alloc(f32, rows * s.outputs());
        defer a.free(y);
        var prng: std.Random.DefaultPrng = .init(5);
        for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
        for (y) |*v| v.* = prng.random().float(f32);
        const all_lrs = [_]f32{ 0.01, 0.02, 0.03, 0.015, 0.025, 0.005, 0.012, 0.018 };
        // 3, 4 and 8 networks (4 and up once broke on the CPU).
        for ([_]usize{ 3, 4, 8 }) |np| for ([_]u32{ 0, 1, 3, 16 }) |threads| {
            const lrs = all_lrs[0..np];
            const be: zn.trainer.Backend = if (threads == 0) .vk else .cpu;
            if (be == .vk and dev == null) continue;
            const pool: ?*cpu.Pool = if (threads > 1) try cpu.Pool.init(a, threads) else null;
            defer if (pool) |pl| pl.deinit();
            var t: Trainer = try .init(a, std.testing.io, s, lrs, 4, .{ .backend = be, .device = dev, .pool = pool });
            defer t.deinit();
            try t.setData(x, y, rows);
            var l: [8]f32 = undefined;
            // A batch that does not divide the rows (the card's last chunk wraps).
            try t.train(2, 17, l[0..np]);
            // Card: chunks of 13 rows, so the last one wraps past the end
            // (the default batch would take all 101 rows at once; the fit
            // tests run that).
            if (be == .vk) t.vk.eval_batch_max = 13;
            try t.setEvalData(x, y, rows);
            var got: [8]f32 = undefined;
            try t.evalLoss(got[0..np]);
            const params = try a.alloc(f32, np * s.paramCount());
            defer a.free(params);
            try t.readParams(params);
            for (0..np) |p| {
                const want = try eval.loss(a, s, params[p * s.paramCount() ..][0..s.paramCount()], x, y, rows);
                try std.testing.expectApproxEqRel(want, got[p], 1e-5);
            }
        };
    }
}
