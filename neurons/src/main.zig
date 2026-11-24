// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The zneuro command: `info` names the GPU it would use.

const std = @import("std");
const zneuro = @import("zneuro");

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
    } else {
        try out.writeAll("usage: zneuro info\n");
    }
}
