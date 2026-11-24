// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The Vulkan backend's foundation: one device for the process, built on
//! zstrata's Vulkan layer (loader, validation in Debug, hybrid waits). The
//! training kernels arrive in N2; N0 proves the card is there and computes.

const std = @import("std");
pub const gpu = @import("gpu");
const vk = gpu.vk;

pub const Device = struct {
    ctx: gpu.Context,
    cmds: gpu.Commands,

    /// Opens the first discrete GPU. Heap-allocated so its address is stable
    /// (pipelines and buffers keep a pointer to the context). Caller frees
    /// with `deinit`.
    pub fn init(gpa: std.mem.Allocator) !*Device {
        const d = try gpa.create(Device);
        errdefer gpa.destroy(d);
        d.ctx = try gpu.Context.init(gpa, .{});
        errdefer d.ctx.deinit();
        d.cmds = try gpu.Commands.init(&d.ctx);
        return d;
    }

    pub fn deinit(d: *Device, gpa: std.mem.Allocator) void {
        d.cmds.deinit(&d.ctx);
        d.ctx.deinit();
        gpa.destroy(d);
    }

    pub fn name(d: *const Device) []const u8 {
        return d.ctx.deviceName();
    }
};

pub const device_local: vk.MemoryPropertyFlags = .{ .device_local = true };
pub const host_seq: vk.MemoryPropertyFlags = .{ .host_visible = true, .host_coherent = true };
pub const storage: vk.BufferUsageFlags = .{ .storage_buffer = true, .transfer_dst = true, .transfer_src = true };

const axpy_spv align(@alignOf(u32)) = @embedFile("axpy.spv").*;

/// y = a * x + y on the card, through device-local buffers and one submit:
/// upload, dispatch, download.
pub fn axpy(d: *Device, a: f32, x: []const f32, y: []f32) !void {
    std.debug.assert(x.len == y.len and x.len > 0);
    const ctx = &d.ctx;
    const bytes = x.len * @sizeOf(f32);
    var bx = try gpu.Buffer.init(ctx, bytes, storage, device_local, .{});
    defer bx.deinit(ctx);
    var by = try gpu.Buffer.init(ctx, bytes, storage, device_local, .{});
    defer by.deinit(ctx);
    var stage = try gpu.Buffer.init(ctx, 2 * bytes, .{ .transfer_src = true, .transfer_dst = true }, host_seq, .{ .host_cached = true });
    defer stage.deinit(ctx);
    const s = stage.slice(f32);
    @memcpy(s[0..x.len], x);
    @memcpy(s[x.len..][0..y.len], y);

    var pipe = try gpu.ComputePipeline.init(ctx, &axpy_spv, 2, 8);
    defer pipe.deinit(ctx);
    pipe.bindBuffers(ctx, &.{ bx.handle, by.handle });

    const Push = extern struct { n: u32, a: f32 };
    const push: Push = .{ .n = @intCast(x.len), .a = a };
    const cmd = d.cmds.cmd;
    try d.cmds.begin(ctx);
    ctx.vkd.cmdCopyBuffer(cmd, stage.handle, bx.handle, &.{.{ .src_offset = 0, .dst_offset = 0, .size = bytes }});
    ctx.vkd.cmdCopyBuffer(cmd, stage.handle, by.handle, &.{.{ .src_offset = bytes, .dst_offset = 0, .size = bytes }});
    gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_write = true }, .{ .compute_shader = true }, .{ .shader_storage_read = true, .shader_storage_write = true });
    pipe.dispatch(ctx, cmd, &push, .{ @intCast((x.len + 63) / 64), 1, 1 });
    gpu.barrier(ctx, cmd, .{ .compute_shader = true }, .{ .shader_storage_write = true }, .{ .copy = true }, .{ .transfer_read = true });
    ctx.vkd.cmdCopyBuffer(cmd, by.handle, stage.handle, &.{.{ .src_offset = 0, .dst_offset = bytes, .size = bytes }});
    gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_write = true }, .{ .host = true }, .{ .host_read = true });
    try d.cmds.submitAndWait(ctx);
    @memcpy(y, s[x.len..][0..y.len]);
}

test "the card computes a * x + y exactly like the CPU" {
    const a = std.testing.allocator;
    const d = Device.init(a) catch |err| {
        std.log.warn("no Vulkan device ({s}); skipping the GPU smoke test", .{@errorName(err)});
        return error.SkipZigTest;
    };
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    var x: [1000]f32 = undefined;
    var y: [1000]f32 = undefined;
    var want: [1000]f32 = undefined;
    for (&x, &y, &want, 0..) |*xi, *yi, *w, i| {
        xi.* = @floatFromInt(i);
        yi.* = 0.5 * @as(f32, @floatFromInt(i % 7));
        w.* = 3.0 * xi.* + yi.*;
    }
    try axpy(d, 3.0, &x, &y);
    // One multiply-add per element; the card may fuse it, so allow one rounding.
    for (y, want) |got, w| try std.testing.expectApproxEqRel(w, got, 1e-6);
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}
