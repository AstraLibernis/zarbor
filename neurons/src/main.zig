// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The zneuro command.
//!   info                 which GPU it would use
//!   bench [options]      train a synthetic network, for timing with hyperfine

const std = @import("std");
const zneuro = @import("zneuro");
const Pool = zneuro.cpu.Pool;

const usage =
    \\usage: zneuro info
    \\       zneuro bench [--backend ref|cpu|vk] [--threads T] [--inputs I] [--hidden H]
    \\                    [--depth D] [--outputs O] [--pop P] [--batch B] [--steps S]
    \\
;

const Bench = struct {
    backend: enum { ref, cpu, vk } = .cpu,
    threads: u32 = 0,
    inputs: u32 = 96,
    hidden: u32 = 128,
    depth: u32 = 2,
    outputs: u32 = 64,
    pop: usize = 1,
    batch: usize = 64,
    steps: usize = 200,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    var out_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &stdout.interface;
    defer out.flush() catch {}; // zsnag:ok nothing useful to do if stdout is gone at exit

    const cmd = if (argv.len > 1) argv[1] else "";
    if (std.mem.eql(u8, cmd, "info")) {
        const d = zneuro.vulkan.Device.init(init.gpa) catch |err| {
            try out.print("no Vulkan device: {s}\n", .{@errorName(err)});
            return;
        };
        defer d.deinit(init.gpa);
        try out.print("GPU: {s}\n", .{d.name()});
    } else if (std.mem.eql(u8, cmd, "bench")) {
        const b = parseBench(argv[2..]) catch {
            try out.writeAll(usage);
            return;
        };
        try bench(init.gpa, init.io, arena, out, b);
    } else {
        try out.writeAll(usage);
    }
}

fn parseBench(args: []const [:0]const u8) !Bench {
    var b: Bench = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const k = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, k, "--backend")) {
            b.backend = std.meta.stringToEnum(@TypeOf(b.backend), v) orelse return error.BadBackend;
        } else if (std.mem.eql(u8, k, "--threads")) {
            b.threads = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "--inputs")) {
            b.inputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "--hidden")) {
            b.hidden = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "--depth")) {
            b.depth = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "--outputs")) {
            b.outputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "--pop")) {
            b.pop = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "--batch")) {
            b.batch = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "--steps")) {
            b.steps = try std.fmt.parseInt(usize, v, 10);
        } else return error.UnknownOption;
    }
    if (i != args.len) return error.MissingValue;
    if (b.depth == 0 or b.pop == 0 or b.batch == 0) return error.BadValue;
    return b;
}

fn bench(gpa: std.mem.Allocator, io: std.Io, arena: std.mem.Allocator, out: *std.Io.Writer, b: Bench) !void {
    const layers = try arena.alloc(zneuro.spec.Layer, b.depth + 1);
    for (layers[0..b.depth]) |*l| l.* = .{ .width = b.hidden, .act = .relu };
    layers[b.depth] = .{ .width = b.outputs, .act = .identity };
    const s: zneuro.Spec = .{ .inputs = b.inputs, .layers = layers, .loss = .mse };
    const rows = 4096;
    var prng: std.Random.DefaultPrng = .init(1);
    const x = try arena.alloc(f32, rows * s.inputs);
    const y = try arena.alloc(f32, rows * s.outputs());
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (y) |*v| v.* = prng.random().float(f32);
    const lr = try arena.alloc(f32, b.pop);
    @memset(lr, 1e-3);
    const loss = try arena.alloc(f32, b.pop);

    switch (b.backend) {
        .ref => {
            var t: zneuro.reference.Trainer = try .init(gpa, s, lr, 1, .{});
            defer t.deinit();
            t.setData(x, y, rows);
            try t.train(b.steps, b.batch, loss);
        },
        .cpu => {
            const pool = try Pool.init(gpa, b.threads);
            defer pool.deinit();
            var t: zneuro.cpu.Trainer = try .init(gpa, s, lr, 1, .{}, pool);
            defer t.deinit();
            t.setData(x, y, rows);
            try t.train(b.steps, b.batch, loss);
        },
        .vk => {
            const d = try zneuro.vulkan.Device.init(gpa);
            defer d.deinit(gpa);
            var t: zneuro.vk_trainer.Trainer = try .init(gpa, io, d, s, lr, 1, .{});
            defer t.deinit();
            try t.setData(x, y, rows);
            try t.train(b.steps, b.batch, loss);
        },
    }
    try out.print("{d} params, last loss {d:.5}\n", .{ s.paramCount(), loss[0] });
}
