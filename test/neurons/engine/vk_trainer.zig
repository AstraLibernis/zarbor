// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/vk_trainer.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Allocator = std.mem.Allocator;
const vulkan = @import("zneuro").vulkan;
const gpu = @import("zneuro").vulkan.gpu;
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const GradTiling = @import("zneuro").vk_trainer.GradTiling;
const Trainer = @import("zneuro").vk_trainer.Trainer;
const reference = @import("zneuro").reference;

fn openDevice(a: Allocator) !*vulkan.Device {
    return vulkan.Device.init(a) catch |err| {
        std.log.warn("no Vulkan device ({s}); skipping", .{@errorName(err)});
        return error.SkipZigTest;
    };
}

fn makeData(a: Allocator, s: Spec, rows: usize, seed: u64) !struct { x: []f32, y: []f32 } {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const x = try a.alloc(f32, rows * s.inputs);
    const y = try a.alloc(f32, rows * s.outputs());
    for (x) |*v| v.* = r.float(f32) * 2 - 1;
    for (y) |*v| v.* = r.float(f32);
    return .{ .x = x, .y = y };
}

fn expectClose(want: []const f32, got: []const f32, rel: f32) !void {
    for (want, got, 0..) |w, g, i| {
        if (@abs(w - g) > rel * @max(@abs(w), 1e-2)) {
            std.debug.print("at {d}: want {d} got {d}\n", .{ i, w, g });
            return error.TestExpectedApproxEqRel;
        }
    }
}

test "scoring more rows than one dispatch may cover still matches the CPU" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    // A tiny net, so the scoring batch would be every row: past 65,535 rows
    // (RADV's limit on workgroups in y) the loss used to come out wrong.
    const s: Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 8, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 100_000;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const data = try makeData(arena.allocator(), s, rows, 3);
    const lrs = [_]f32{0.01};
    var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, .{});
    defer card.deinit();
    try card.setEvalData(data.x, data.y, rows);
    try std.testing.expect(card.eval_batch <= card.maxRows());
    var got: [1]f32 = undefined;
    try card.evalLoss(&got);
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    try card.readParams(params);
    const want = try @import("zneuro").eval.loss(a, s, params, data.x, data.y, rows);
    try std.testing.expectApproxEqRel(want, got[0], 1e-4);
}

test "the card matches the reference: odd widths, two networks, both losses" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 5 }, .{ .start = 5, .len = 9 } };
    // Outputs 0, 4 and 40-44 in no group (their deltas are zero); 33 groups:
    // more than one wave's invocations, so some take two.
    var gap: [33]spec_mod.Group = undefined;
    gap[0] = .{ .start = 1, .len = 3 };
    for (gap[1..], 0..) |*g, i| g.* = .{ .start = @intCast(5 + i), .len = 1 };
    gap[32] = .{ .start = 37, .len = 3 };
    const specs = [_]Spec{
        .{ .inputs = 13, .layers = &.{ .{ .width = 37, .act = .tanh }, .{ .width = 20, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse },
        .{ .inputs = 64, .layers = &.{ .{ .width = 48, .act = .relu }, .{ .width = 14, .act = .identity } }, .loss = .{ .softmax_groups = &groups } },
        .{ .inputs = 10, .layers = &.{ .{ .width = 24, .act = .relu }, .{ .width = 45, .act = .identity } }, .loss = .{ .softmax_groups = &gap } },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const data = try makeData(arena.allocator(), s, 50, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        var ref: reference.Trainer = try .init(a, s, &lrs, 5, .{});
        defer ref.deinit();
        var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, .{});
        defer card.deinit();
        ref.setData(data.x, data.y, 50);
        try card.setData(data.x, data.y, 50);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(3, 21, &l1);
        try card.train(3, 21, &l2);
        const got = try arena.allocator().alloc(f32, ref.params.len);
        try card.readParams(got);
        try expectClose(ref.params, got, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
    }
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}

test "the card's gradient equals the reference's batch-mean gradient" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 4 }, .{ .start = 4, .len = 3 } };
    const specs = [_]Spec{
        .{ .inputs = 9, .layers = &.{ .{ .width = 17, .act = .tanh }, .{ .width = 11, .act = .relu }, .{ .width = 5, .act = .identity } }, .loss = .mse },
        .{ .inputs = 6, .layers = &.{ .{ .width = 19, .act = .relu }, .{ .width = 7, .act = .identity } }, .loss = .{ .softmax_groups = &groups } },
        .{ .inputs = 7, .layers = &.{ .{ .width = 15, .act = .leaky_relu }, .{ .width = 13, .act = .sigmoid }, .{ .width = 12, .act = .softplus }, .{ .width = 10, .act = .elu }, .{ .width = 3, .act = .identity } }, .loss = .mse },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 13;
        const data = try makeData(aa, s, rows, 21);
        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
        defer card.deinit();
        try card.setData(data.x, data.y, rows);
        var l: [1]f32 = undefined;
        try card.train(1, batch, &l);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);

        // The reference gradient at the starting parameters, on step 0's rows.
        const params = try aa.alloc(f32, s.paramCount());
        spec_mod.initParams(s, 2, params);
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
        try expectClose(want, got, 1e-3);
    }
}

/// Blocks on odd grids: square 3x3 and 1x1 into a wall; masked star and
/// lopsided patches with a block as the output (a softmax per cell); a 5x5
/// square past one 16-wide channel run.
const conv_g: spec_mod.Grid = .{ .h = 5, .w = 6, .c = 2 };

const conv_g1: spec_mod.Grid = .{ .h = 4, .w = 3, .c = 1 };

const cell_groups = blk: {
    var g: [30]spec_mod.Group = undefined;
    for (&g, 0..) |*x, i| x.* = .{ .start = 2 * i, .len = 2 };
    break :blk g;
};

const conv_specs = [_]Spec{
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{ .convOn(conv_g, 4, 3, .tanh), .convOn(conv_g, 3, 1, .relu), .{ .width = 3, .act = .identity } }, .loss = .mse },
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{
        .convWith(conv_g, spec_mod.Patch.star.conv(3, 2), .elu),
        .convWith(conv_g, spec_mod.Patch.above.conv(2, 1), .identity),
    }, .loss = .{ .softmax_groups = &cell_groups } },
    .{ .inputs = conv_g1.size(), .grid = conv_g1, .layers = &.{ .convOn(conv_g1, 17, 5, .sigmoid), .convOn(conv_g1, 1, 3, .identity) }, .loss = .mse },
    // Volumes (D3): a narrow 3x3x3 cube, then the 3D plus with a hub (the
    // narrow forward and delta kernels, hub kernels), then a wall.
    .{ .inputs = vol_g.size(), .grid = vol_g, .layers = &.{
        .convWith(vol_g, spec_mod.Solid.cube.conv(4, 1), .tanh),
        .convWith(vol_g, .{ .channels = 3, .k = 3, .kd = 3, .mask = spec_mod.Solid.faces.mask(1), .hub = true }, .relu),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse },
    // Wide: a reach-2 ball (mask bits past 64) of 18, then a 1x1 of 17 with
    // a hub (the tiled forward, gradient and delta kernels), then a wall.
    .{ .inputs = vol_g.size(), .grid = vol_g, .layers = &.{
        .convWith(vol_g, spec_mod.Solid.ball.conv(18, 2), .elu),
        .convWith(vol_g, .{ .channels = 17, .k = 1, .hub = true }, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse },
    // A flat board with a hub.
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{ .convWith(conv_g, .{ .channels = 4, .k = 3, .hub = true }, .relu), .convOn(conv_g, 2, 1, .identity) }, .loss = .{ .softmax_groups = &cell_groups } },
};

const vol_g: spec_mod.Grid = .{ .d = 3, .h = 4, .w = 3, .c = 2 };

test "blocks on the card: the gradient equals the reference's" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    for (conv_specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 13;
        const data = try makeData(aa, s, rows, 21);
        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
        defer card.deinit();
        try card.setData(data.x, data.y, rows);
        var l: [1]f32 = undefined;
        try card.train(1, batch, &l);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);
        const params = try aa.alloc(f32, s.paramCount());
        spec_mod.initParams(s, 2, params);
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
        try expectClose(want, got, 1e-3);
        // Masked weights get exactly zero (any window; a hub's follow the window's).
        for (s.layers, 0..) |layer, li| {
            const cv = layer.conv orelse continue;
            if (cv.mask == null) continue;
            const cin = s.gridIn(li).c;
            const row = cv.row(cin);
            const w = got[s.weightOffset(li)..s.biasOffset(li)];
            for (0..cv.channels) |co| for (0..cv.window()) |pos| {
                if (!cv.seesAt(pos)) for (w[co * row + pos * cin ..][0..cin]) |v| try std.testing.expectEqual(0, v);
            };
        }
    }
}

test "blocks on the card train like the reference: two networks, with and without dropout" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    for (conv_specs) |s| for ([_]f32{ 0, 0.3 }) |rate| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const data = try makeData(arena.allocator(), s, 30, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        const cfg: spec_mod.Adam = .{ .dropout = rate };
        var ref: reference.Trainer = try .init(a, s, &lrs, 5, cfg);
        defer ref.deinit();
        var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, cfg);
        defer card.deinit();
        ref.setData(data.x, data.y, 30);
        try card.setData(data.x, data.y, 30);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(3, 17, &l1);
        try card.train(3, 17, &l2);
        const got = try arena.allocator().alloc(f32, ref.params.len);
        try card.readParams(got);
        try expectClose(ref.params, got, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
    };
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}

test "the card refuses locally connected (unshared) blocks" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const g: spec_mod.Grid = .{ .h = 3, .w = 3, .c = 1 };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{ .convWith(g, .{ .channels = 2, .k = 3, .shared = false }, .relu), .convOn(g, 1, 1, .identity) }, .loss = .mse };
    try std.testing.expect(!Trainer.supports(s));
    try std.testing.expectError(error.NotOnCard, Trainer.init(a, std.testing.io, d, s, &.{0.01}, 1, .{}));
    try std.testing.expect(Trainer.supports(conv_specs[0]));
}

test "a masked block on the card ignores weights outside its mask, even nonzero ones" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    // A narrow spec (per-output kernels) and a wide one (tiled kernels).
    // And a volume: a ball with mask bits past 64, under a hub.
    for ([_]Spec{ conv_specs[1], wide_spec, conv_specs[4] }) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 17;
        const data = try makeData(aa, s, rows, 4);
        // Every weight nonzero, the masked ones included (training keeps them
        // at zero, so only loaded parameters can show this).
        const params = try aa.alloc(f32, s.paramCount());
        var prng: std.Random.DefaultPrng = .init(6);
        for (params) |*v| v.* = prng.random().float(f32) - 0.5;
        var ref: reference.Trainer = try .init(a, s, &.{0.01}, 1, .{});
        defer ref.deinit();
        @memcpy(ref.params, params);
        // The reference skips masked positions: zero them for its copy only.
        for (s.layers, 0..) |layer, li| {
            const cv = layer.conv orelse continue;
            const cin = s.gridIn(li).c;
            const row = cv.row(cin);
            const w = ref.params[s.weightOffset(li)..s.biasOffset(li)];
            for (0..cv.channels) |co| for (0..cv.window()) |pos| {
                if (!cv.seesAt(pos)) @memset(w[co * row + pos * cin ..][0..cin], 0);
            };
        }
        // The gradient at those parameters on step 0's rows (Adam's first
        // step keeps only a gradient's sign, so check the gradient itself).
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, ref.params, xb, yb, batch, want, scratch);

        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 1, .{});
        defer card.deinit();
        const zeros = try aa.alloc(f32, params.len);
        @memset(zeros, 0);
        try card.restoreState(params, zeros, zeros, 0);
        ref.setData(data.x, data.y, rows);
        try card.setData(data.x, data.y, rows);
        var l1: [1]f32 = undefined;
        var l2: [1]f32 = undefined;
        try ref.train(1, batch, &l1);
        try card.train(1, batch, &l2);
        try expectClose(&l1, &l2, 1e-4);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);
        try expectClose(want, got, 1e-3);
    }
}

/// Wide blocks: every tiled path with partial tiles in both directions and
/// the gradient cut into many slices (33 channels: two channel tiles; a
/// reach-2 star mask: 25*33 + 1 columns; 9x11 cells x 37 rows: 3,663 q),
/// a wide layer on narrow input, and a narrow 1x1 output on wide input.
const wide_g: spec_mod.Grid = .{ .h = 9, .w = 11, .c = 3 };

const wide_spec: Spec = .{ .inputs = wide_g.size(), .grid = wide_g, .layers = &.{
    .convOn(wide_g, 33, 3, .relu),
    .convWith(wide_g, spec_mod.Patch.star.conv(18, 2), .tanh),
    .convOn(wide_g, 2, 1, .identity),
}, .loss = .mse };

test "wide blocks on the card: tiles and slices give the reference's gradient and training" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s = wide_spec;
    try s.validate();
    // The sizes this test exists for.
    const g1 = GradTiling.ofLayer(s, 1, 37).?;
    try std.testing.expect(g1.tiles_m == 1 and g1.tiles_n > 1 and g1.slices > 1);
    try std.testing.expect(GradTiling.ofLayer(s, 0, 37).?.tiles_m == 2);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const rows = 50;
    const batch = 37;
    const data = try makeData(aa, s, rows, 8);

    var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
    defer card.deinit();
    try card.setData(data.x, data.y, rows);
    var l: [1]f32 = undefined;
    try card.train(1, batch, &l);
    const got = try aa.alloc(f32, s.paramCount());
    try card.readGrad(got);
    const params = try aa.alloc(f32, s.paramCount());
    spec_mod.initParams(s, 2, params);
    const xb = try aa.alloc(f32, batch * s.inputs);
    const yb = try aa.alloc(f32, batch * s.outputs());
    reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
    const want = try aa.alloc(f32, s.paramCount());
    @memset(want, 0);
    const scratch = try aa.alloc(f32, 2 * s.totalWidth());
    _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
    try expectClose(want, got, 1e-3);

    // Three steps with dropout, two networks.
    const lrs = [_]f32{ 0.01, 0.003 };
    const cfg: spec_mod.Adam = .{ .dropout = 0.2 };
    var ref: reference.Trainer = try .init(a, s, &lrs, 5, cfg);
    defer ref.deinit();
    var two: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, cfg);
    defer two.deinit();
    ref.setData(data.x, data.y, rows);
    try two.setData(data.x, data.y, rows);
    var l1: [2]f32 = undefined;
    var l2: [2]f32 = undefined;
    try ref.train(3, batch, &l1);
    try two.train(3, batch, &l2);
    const p2 = try aa.alloc(f32, ref.params.len);
    try two.readParams(p2);
    try expectClose(ref.params, p2, 1e-3);
    try expectClose(&l1, &l2, 1e-4);
}

test "on the card, a population of wide blocks trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s = wide_spec;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const data = try makeData(aa, s, 40, 3);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, std.testing.io, d, s, &lrs, 7, .{});
    defer all.deinit();
    try all.setData(data.x, data.y, 40);
    var l3: [3]f32 = undefined;
    try all.train(4, 23, &l3);
    const got = try aa.alloc(f32, 3 * s.paramCount());
    try all.readParams(got);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, std.testing.io, d, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        try one.setData(data.x, data.y, 40);
        var l1: [1]f32 = undefined;
        try one.train(4, 23, &l1);
        const want = try aa.alloc(f32, s.paramCount());
        try one.readParams(want);
        try std.testing.expectEqualSlices(f32, want, got[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "on the card, a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const groups = [_]spec_mod.Group{.{ .start = 0, .len = 6 }};
    const s: Spec = .{ .inputs = 11, .layers = &.{ .{ .width = 23, .act = .tanh }, .{ .width = 6, .act = .identity } }, .loss = .{ .softmax_groups = &groups } };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const data = try makeData(aa, s, 60, 3);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, std.testing.io, d, s, &lrs, 7, .{});
    defer all.deinit();
    try all.setData(data.x, data.y, 60);
    var l3: [3]f32 = undefined;
    try all.train(6, 20, &l3);
    const got = try aa.alloc(f32, 3 * s.paramCount());
    try all.readParams(got);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, std.testing.io, d, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        try one.setData(data.x, data.y, 60);
        var l1: [1]f32 = undefined;
        try one.train(6, 20, &l1);
        const want = try aa.alloc(f32, s.paramCount());
        try one.readParams(want);
        try std.testing.expectEqualSlices(f32, want, got[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "split into several submits, the card gives the same bits as one long run" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s: Spec = .{ .inputs = 20, .layers = &.{ .{ .width = 30, .act = .tanh }, .{ .width = 4, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const data = try makeData(arena.allocator(), s, 100, 3);
    const lrs = [_]f32{0.01};
    var one: Trainer = try .init(a, std.testing.io, d, s, &lrs, 1, .{});
    defer one.deinit();
    var many: Trainer = try .init(a, std.testing.io, d, s, &lrs, 1, .{});
    defer many.deinit();
    try one.setData(data.x, data.y, 100);
    try many.setData(data.x, data.y, 100);
    var l: [1]f32 = undefined;
    one.steps_per_submit = 40;
    try one.train(40, 32, &l);
    many.steps_per_submit = 3;
    for (0..4) |_| try many.train(10, 32, &l);
    const p1 = try arena.allocator().alloc(f32, s.paramCount());
    const p2 = try arena.allocator().alloc(f32, s.paramCount());
    try one.readParams(p1);
    try many.readParams(p2);
    try std.testing.expectEqualSlices(f32, p1, p2);
}
