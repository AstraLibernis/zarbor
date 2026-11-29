// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where blocks (conv layers) train fastest: time per step of Life
//! networks on one CPU thread, on the whole pool, and on the card, by
//! board side, block stack and batch (placement.perStep: the slope
//! between k and 2k steps, after warm-up). One thread matters because the
//! sweeps run many single-thread jobs side by side; the card runs its jobs
//! one after another, so its rival is `threads` single-thread jobs at once.
//!
//! `fill`: what keeps the card busy. A population of P networks trains in
//! the same dispatches, so P x batch is the work per step; swept for
//! blocks and walls against the CPU running the same networks as
//! single-thread jobs side by side.
//!
//!   zig build blockspeed -Doptimize=ReleaseFast && zig-out/bin/blockspeed [fill]

const std = @import("std");
const zn = @import("zneuro");
const spec = zn.spec;

const Case = struct { side: u32, blocks: []const u32, k: u32 = 3, batch: usize };

const cases = [_]Case{
    .{ .side = 8, .blocks = &.{16}, .batch = 64 },
    .{ .side = 16, .blocks = &.{16}, .batch = 64 },
    .{ .side = 32, .blocks = &.{16}, .batch = 64 },
    .{ .side = 32, .blocks = &.{16}, .batch = 8 },
    .{ .side = 32, .blocks = &.{16}, .batch = 256 },
    .{ .side = 16, .blocks = &.{ 16, 16 }, .batch = 64 },
    .{ .side = 16, .blocks = &.{ 32, 32, 32 }, .batch = 64 },
    .{ .side = 16, .blocks = &.{2}, .batch = 64 },
    .{ .side = 16, .blocks = &.{16}, .k = 5, .batch = 64 },
    .{ .side = 64, .blocks = &.{16}, .batch = 64 },
};

/// Timing per backend: long enough to read a slope, short enough for a table.
const min_ns: f64 = 200e6;

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const io = init.io;
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 2 or (args.len == 2 and !std.mem.eql(u8, args[1], "fill") and !std.mem.eql(u8, args[1], "profile"))) {
        try out.print("usage: blockspeed [fill | profile]\n", .{});
        try out.flush();
        std.process.exit(2);
    }
    const cores = try std.Thread.getCpuCount();
    const threads: u32 = @intCast(@max(1, cores - 1));
    const pool = try zn.cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    const dev = try zn.vulkan.Device.init(gpa);
    defer dev.deinit(gpa);
    if (args.len > 1 and std.mem.eql(u8, args[1], "fill")) {
        try fill(gpa, io, out, dev, threads);
        return out.flush();
    }
    if (args.len > 1 and std.mem.eql(u8, args[1], "profile")) {
        try profile(gpa, io, out, dev);
        return out.flush();
    }

    try out.print("# Blocks: time per step (ms), Life, one generation\n\n{d} pool threads; card {s}. The last column compares throughput: {d} single-thread jobs measured running at once, against the card running jobs one at a time.\n\n", .{ threads, dev.name(), threads });
    try out.print("| board | blocks | k | batch | knobs | 1 thread | pool | card | card vs pool | card vs {d} jobs at once |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{threads});
    try out.flush();
    for (cases) |c| {
        var set = try zn.challenges.make(gpa, .{ .kind = .life, .level = c.side, .rows = 512, .test_rows = 1 });
        defer set.deinit(gpa);
        const g = set.grid.?;
        var layers: std.ArrayList(spec.Layer) = .empty;
        defer layers.deinit(gpa);
        for (c.blocks) |ch| try layers.append(gpa, .convOn(g, ch, c.k, .relu));
        try layers.append(gpa, .convOn(g, 2, 1, .identity));
        const s: spec.Spec = .{ .inputs = g.size(), .grid = g, .layers = layers.items, .loss = set.loss() };
        try s.validate();
        const one = try timeOn(gpa, io, s, .{ .backend = .cpu }, &set, c.batch);
        const all = try timeOn(gpa, io, s, .{ .backend = .cpu, .pool = pool }, &set, c.batch);
        const card = try timeOn(gpa, io, s, .{ .backend = .vk, .device = dev }, &set, c.batch);
        // Measured, not one / threads: 8 cores carry the 16 threads.
        const steps: usize = @max(4, @as(usize, @trunc(300e6 / one)));
        const side = try sideBySide(gpa, io, s, &set, c.batch, steps, threads) / @as(f64, @floatFromInt(steps * threads));
        try out.print("| {d}x{d} | {any} | {d} | {d} | {d} | {d:.3} | {d:.3} | {d:.3} | {d:.2}x | {d:.2}x |\n", .{
            c.side, c.side, c.blocks, c.k, c.batch, s.paramCount(), one / 1e6, all / 1e6, card / 1e6, all / card, side / card,
        });
        try out.flush();
    }
}

fn timeOn(gpa: std.mem.Allocator, io: std.Io, s: spec.Spec, opts: zn.trainer.Options, set: *const zn.challenges.Set, batch: usize) !f64 {
    return timePop(gpa, io, s, opts, set, batch, 1);
}

/// Time per step of a population of `pop` networks training together.
fn timePop(gpa: std.mem.Allocator, io: std.Io, s: spec.Spec, opts: zn.trainer.Options, set: *const zn.challenges.Set, batch: usize, pop: usize) !f64 {
    const lr = try gpa.alloc(f32, pop);
    defer gpa.free(lr);
    @memset(lr, 1e-3);
    var t: zn.Trainer = try .init(gpa, io, s, lr, 1, opts);
    defer t.deinit();
    try t.setData(set.x, set.y, set.challenge.rows);
    return zn.placement.perStep(io, &t, batch, min_ns);
}

/// Wall time (ns) of `threads` single-thread jobs training `steps` steps
/// each at once, every job its own trainer (as the sweeps run them).
fn sideBySide(gpa: std.mem.Allocator, io: std.Io, s: spec.Spec, set: *const zn.challenges.Set, batch: usize, steps: usize, threads: u32) !f64 {
    const Side = struct {
        io: std.Io,
        s: spec.Spec,
        set: *const zn.challenges.Set,
        batch: usize,
        steps: usize,
        failed: std.atomic.Value(bool) = .init(false),

        fn work(ctx: *anyopaque, _: usize, start: usize, end: usize) void {
            const job: *@This() = @ptrCast(@alignCast(ctx));
            for (start..end) |_| job.one() catch {
                job.failed.store(true, .monotonic);
            };
        }
        fn one(job: *@This()) !void {
            const a = std.heap.smp_allocator;
            var t: zn.Trainer = try .init(a, job.io, job.s, &.{1e-3}, 1, .{ .backend = .cpu });
            defer t.deinit();
            try t.setData(job.set.x, job.set.y, job.set.challenge.rows);
            var l: [1]f32 = undefined;
            try t.train(job.steps, job.batch, &l);
        }
    };
    const pool = try zn.cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    var job: Side = .{ .io = io, .s = s, .set = set, .batch = batch, .steps = steps };
    const t0 = std.Io.Clock.awake.now(io);
    // One job per worker.
    pool.parallelFor(threads, &job, Side.work, 1);
    const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
    if (job.failed.load(.monotonic)) return error.JobFailed;
    return ns;
}

// ---- fill: what keeps the card busy ---------------------------------------

const FillCase = struct {
    name: []const u8,
    challenge: zn.challenges.Challenge,
    /// Blocks (on the challenge's grid) or, when empty, these walls.
    blocks: []const u32 = &.{},
    walls: []const u32 = &.{},
};

const fill_cases = [_]FillCase{
    .{ .name = "blocks 8,8 on 16x16 Life", .challenge = .{ .kind = .life, .level = 16, .rows = 512, .test_rows = 1 }, .blocks = &.{ 8, 8 } },
    .{ .name = "blocks 8,8 on 32x32 Life", .challenge = .{ .kind = .life, .level = 32, .rows = 512, .test_rows = 1 }, .blocks = &.{ 8, 8 } },
    .{ .name = "walls 64,64 on spirals (2 in, 3 out)", .challenge = .{ .kind = .spirals, .level = 3, .rows = 4096, .test_rows = 1 }, .walls = &.{ 64, 64 } },
    .{ .name = "walls 256,256 on 16x16 Life (256 in, 512 out)", .challenge = .{ .kind = .life, .level = 16, .rows = 512, .test_rows = 1 }, .walls = &.{ 256, 256 } },
};
const fill_batches = [_]usize{ 8, 32, 128, 512 };
const fill_pops = [_]usize{ 1, 4, 16, 64, 256 };
/// Largest networks x rows per step measured (card memory and time).
const max_fill: usize = 16384;

/// The card's time per step over population size and batch, against the
/// CPU doing the same work as single-thread jobs on every thread.
fn fill(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, dev: *zn.vulkan.Device, threads: u32) !void {
    try out.print("# What keeps the card busy: population x batch\n\nCard {s}. Each cell: card ms per step / card throughput against {d} single-thread CPU jobs side by side (x > 1: the card does more network-rows per second). A population of P networks trains in the same dispatches; the CPU throughput is measured with {d} single-thread jobs (P = 1) running at once; its line below compares that with 1 thread x {d} (8 cores carry 16 threads, so it is well below 1).\n", .{ dev.name(), threads, threads, threads });
    for (fill_cases) |c| {
        var set = try zn.challenges.make(gpa, c.challenge);
        defer set.deinit(gpa);
        var layers: std.ArrayList(spec.Layer) = .empty;
        defer layers.deinit(gpa);
        if (c.blocks.len > 0) {
            const g = set.grid.?;
            for (c.blocks) |ch| try layers.append(gpa, .convOn(g, ch, 3, .relu));
            try layers.append(gpa, .convOn(g, 2, 1, .identity));
        } else {
            for (c.walls) |wd| try layers.append(gpa, .{ .width = wd, .act = .relu });
            try layers.append(gpa, .{ .width = set.outputs, .act = .identity });
        }
        const s: spec.Spec = .{ .inputs = set.inputs, .grid = if (c.blocks.len > 0) set.grid else null, .layers = layers.items, .loss = set.loss() };
        try s.validate();
        try out.print("\n## {s} ({d} knobs per network)\n\n| networks \\ batch |", .{ c.name, s.paramCount() });
        for (fill_batches) |b| try out.print(" {d} |", .{b});
        try out.print("\n| ---: |", .{});
        for (fill_batches) |_| try out.print(" ---: |", .{});
        try out.print("\n", .{});
        var cpu_row_ns: [fill_batches.len]f64 = undefined;
        for (fill_batches, 0..) |b, bi| {
            cpu_row_ns[bi] = try timePop(gpa, io, s, .{ .backend = .cpu }, &set, b, 1) / @as(f64, @floatFromInt(b));
        }
        try out.print("| CPU, 1 thread, ms per step at P = 1 |", .{});
        for (fill_batches, 0..) |b, bi| try out.print(" {d:.3} |", .{cpu_row_ns[bi] * @as(f64, @floatFromInt(b)) / 1e6});
        try out.print("\n| CPU, {d} jobs at once: measured / assumed throughput |", .{threads});
        // ns per network-row with every thread busy (what the card competes with).
        var all_row_ns: [fill_batches.len]f64 = undefined;
        for (fill_batches, 0..) |b, bi| {
            const one_step = cpu_row_ns[bi] * @as(f64, @floatFromInt(b));
            const steps: usize = @max(4, @as(usize, @trunc(300e6 / one_step)));
            const wall = try sideBySide(gpa, io, s, &set, b, steps, threads);
            all_row_ns[bi] = wall / @as(f64, @floatFromInt(steps * b * threads));
            try out.print(" {d:.2} |", .{cpu_row_ns[bi] / @as(f64, @floatFromInt(threads)) / all_row_ns[bi]});
        }
        try out.print("\n", .{});
        try out.flush();
        for (fill_pops) |p| {
            try out.print("| {d} |", .{p});
            for (fill_batches, 0..) |b, bi| {
                if (p * b > max_fill) {
                    try out.print(" - |", .{});
                    continue;
                }
                const card = try timePop(gpa, io, s, .{ .backend = .vk, .device = dev }, &set, b, p);
                const work: f64 = @floatFromInt(p * b);
                const cpu_ns = all_row_ns[bi] * work;
                try out.print(" {d:.3} / {d:.2}x |", .{ card / 1e6, cpu_ns / card });
            }
            try out.print("\n", .{});
            try out.flush();
        }
    }
}

// ---- profile: where the card's step goes -----------------------------------

const profile_cases = [_]Case{
    .{ .side = 16, .blocks = &.{ 8, 8 }, .batch = 16 },
    .{ .side = 32, .blocks = &.{ 8, 8 }, .batch = 16 },
    .{ .side = 16, .blocks = &.{16}, .batch = 64 },
    .{ .side = 16, .blocks = &.{ 32, 32, 32 }, .batch = 64 },
    .{ .side = 16, .blocks = &.{ 64, 64 }, .batch = 64 },
    .{ .side = 32, .blocks = &.{ 32, 32 }, .batch = 16 },
};

/// GPU time per step of each kernel kind (timestamps around every dispatch),
/// and the multiply-adds per second the conv kernels reach.
fn profile(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, dev: *zn.vulkan.Device) !void {
    const K = zn.vk_trainer.Trainer.Kernel;
    try out.print("# Where the card's step goes (ms per step, GPU timestamps)\n\nCard {s}. GMAC/s: the conv multiply-adds of a step (forward, deltas, gradients) over the conv kernels' time.\n\n", .{dev.name()});
    try out.print("| board | blocks | batch | conv forward | conv delta | conv grad (tiles + slices) | loss | adam | total | conv GMAC/s |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{});
    for (profile_cases) |c| {
        var set = try zn.challenges.make(gpa, .{ .kind = .life, .level = c.side, .rows = 512, .test_rows = 1 });
        defer set.deinit(gpa);
        const g = set.grid.?;
        var layers: std.ArrayList(spec.Layer) = .empty;
        defer layers.deinit(gpa);
        for (c.blocks) |ch| try layers.append(gpa, .convOn(g, ch, c.k, .relu));
        try layers.append(gpa, .convOn(g, 2, 1, .identity));
        const s: spec.Spec = .{ .inputs = g.size(), .grid = g, .layers = layers.items, .loss = set.loss() };
        try s.validate();
        var t: zn.Trainer = try .init(gpa, io, s, &.{1e-3}, 1, .{ .backend = .vk, .device = dev });
        defer t.deinit();
        try t.setData(set.x, set.y, set.challenge.rows);
        var l: [1]f32 = undefined;
        try t.train(20, c.batch, &l); // warm-up: clocks ramp
        const ns = try t.vk.profileStep(16, c.batch);
        var total: f64 = 0;
        for (ns) |v| total += v;
        // Forward MACs per row; deltas and gradients each cost the same
        // (the first layer's deltas are not computed).
        var mac: f64 = 0;
        var first: f64 = 0;
        var cin: u32 = g.c;
        for (layers.items, 0..) |layer, li| {
            const cv = layer.conv.?;
            const m: f64 = @floatFromInt(@as(u64, g.h) * g.w * cv.k * cv.k * cin * cv.channels);
            mac += m;
            if (li == 0) first = m;
            cin = cv.channels;
        }
        const step_mac = (3 * mac - first) * @as(f64, @floatFromInt(c.batch));
        const grad_ns = ns[@backingInt(K.conv_grad_w)] + ns[@backingInt(K.conv_grad_sum)];
        const fwd_ns = ns[@backingInt(K.conv_forward)] + ns[@backingInt(K.conv_forward_narrow)];
        const delta_ns = ns[@backingInt(K.conv_delta)] + ns[@backingInt(K.conv_delta_narrow)];
        const conv_ns = fwd_ns + delta_ns + grad_ns;
        try out.print("| {d}x{d} | {any} | {d} | {d:.3} | {d:.3} | {d:.3} + {d:.3} | {d:.3} | {d:.3} | {d:.3} | {d:.0} |\n", .{
            c.side,                                c.side,                              c.blocks,                          c.batch,
            fwd_ns / 1e6, delta_ns / 1e6, ns[@backingInt(K.conv_grad_w)] / 1e6, ns[@backingInt(K.conv_grad_sum)] / 1e6, ns[@backingInt(K.loss)] / 1e6,
            ns[@backingInt(K.adam)] / 1e6,         total / 1e6,                         step_mac / conv_ns,
        });
        try out.flush();
    }
}
