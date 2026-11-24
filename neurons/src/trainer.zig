// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One trainer type over the backends, so a caller writes one code path and
//! lets `placement.Model.choose` (or a flag) pick where it runs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");
const vk_trainer = @import("vk_trainer.zig");
const vulkan = @import("vulkan.zig");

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

    /// The CPU backend borrows the data; the card copies it.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        switch (t.*) {
            .cpu => |*b| b.setData(x, y, rows),
            .vk => |*b| try b.setData(x, y, rows),
        }
    }

    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) !void {
        switch (t.*) {
            inline else => |*b| try b.train(steps, batch, last_loss),
        }
    }

    /// Every network's parameters, P blocks of `spec().paramCount()`.
    pub fn readParams(t: *Trainer, out: []f32) !void {
        switch (t.*) {
            .cpu => |*b| @memcpy(out, b.params),
            .vk => |*b| try b.readParams(out),
        }
    }
};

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
