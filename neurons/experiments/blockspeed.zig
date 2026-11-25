// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Where blocks (conv layers) train fastest: time per step of Life
//! networks on one CPU thread, on the whole pool, and on the card, by
//! board side, block stack and batch (placement.perStep: the slope
//! between k and 2k steps, after warm-up). One thread matters because the
//! sweeps run many single-thread jobs side by side; the card runs its jobs
//! one after another, so its rival is `threads` single-thread jobs at once.
//!
//!   zig build blockspeed -Doptimize=ReleaseFast && zig-out/bin/blockspeed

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
    const cores = try std.Thread.getCpuCount();
    const threads: u32 = @intCast(@max(1, cores - 1));
    const pool = try zn.cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    const dev = try zn.vulkan.Device.init(gpa);
    defer dev.deinit(gpa);

    try out.print("# Blocks: time per step (ms), Life, one generation\n\n{d} pool threads; card {s}. 'jobs/s' compares throughput: {d} single-thread jobs side by side against the card running jobs one at a time.\n\n", .{ threads, dev.name(), threads });
    try out.print("| board | blocks | k | batch | knobs | 1 thread | pool | card | card vs pool | card vs {d} x 1 thread |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{threads});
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
        try out.print("| {d}x{d} | {any} | {d} | {d} | {d} | {d:.3} | {d:.3} | {d:.3} | {d:.2}x | {d:.2}x |\n", .{
            c.side, c.side, c.blocks, c.k, c.batch, s.paramCount(), one / 1e6, all / 1e6, card / 1e6, all / card, one / @as(f64, @floatFromInt(threads)) / card,
        });
        try out.flush();
    }
}

fn timeOn(gpa: std.mem.Allocator, io: std.Io, s: spec.Spec, opts: zn.trainer.Options, set: *const zn.challenges.Set, batch: usize) !f64 {
    var t: zn.Trainer = try .init(gpa, io, s, &.{1e-3}, 1, opts);
    defer t.deinit();
    try t.setData(set.x, set.y, set.challenge.rows);
    return zn.placement.perStep(io, &t, batch, min_ns);
}
