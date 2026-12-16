// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/trainer.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const cpu = @import("zneuro").cpu;
const vulkan = @import("zneuro").vulkan;
const Backend = @import("zneuro").trainer.Backend;
const Trainer = @import("zneuro").trainer.Trainer;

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
    const reference = @import("zneuro").reference;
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
    const reference = @import("zneuro").reference;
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
