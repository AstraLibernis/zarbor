// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Placement by measurement: a training job runs where a short trial of that
//! very job says it is faster, and the decision is cached by job shape so a
//! repeated job (the same network trained again, round after round) is
//! measured once.
//!
//! Why not a fitted cost model: one was tried first (2026-11-24). A line per
//! backend in "work" (networks x rows x parameters) fitted the CPU well but
//! not the card, whose first-version kernels loop over the batch or the
//! inputs inside each invocation; it picked the faster backend on only 3 of
//! 7 unseen shapes. A trial of the real job has no such blind spot.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");
const vulkan = @import("vulkan.zig");
const trainer = @import("trainer.zig");
const vk_trainer = @import("vk_trainer.zig");
const Backend = trainer.Backend;

/// What a trial measured, per training step.
pub const Trial = struct {
    cpu_ns: f64,
    gpu_ns: f64,

    /// The faster backend for a job of `steps` steps. `open_ns`: what the
    /// card would still cost before its first step (opening the device,
    /// pipelines, upload); 0 when the caller already has everything open.
    pub fn choose(t: Trial, steps: usize, open_ns: f64) Backend {
        const n: f64 = @floatFromInt(steps);
        return if (n * t.gpu_ns + open_ns < n * t.cpu_ns) .vk else .cpu;
    }
};

/// Nanoseconds per step of `t` in steady state, on batches of `batch`.
///
/// Every `train` call has a fixed cost on top of its steps (on the card a
/// separate submit to read the losses back). A long job hides it; a short
/// trial would not. So the per-step cost is the slope between a run of k
/// steps and one of 2k, which cancels any per-call cost: k doubles until the
/// 2k run lasts `min_ns`. On the card each run is one submit, as in a long
/// job. A warm-up comes first: `min_ns / 2`, and at least `card_warm_ns` on
/// the card, whose clocks drop while it idles (during the CPU half of a
/// trial) and take tens of milliseconds to come back under load. With only
/// a few milliseconds of warm-up, short trials read the card up to 1.7x slow
/// and picked wrong on 2 of 10 shapes.
pub fn perStep(io: std.Io, t: *trainer.Trainer, batch: usize, min_ns: f64) !f64 {
    return perStepWarm(io, t, batch, min_ns, if (t.* == .vk) card_warm_ns else 0);
}

/// `perStep` with the card's warm-up chosen by the caller: a series of
/// trials back to back keeps the card's clocks up, so only the first needs
/// `card_warm_ns` (zneuro.runner).
pub fn perStepWarm(io: std.Io, t: *trainer.Trainer, batch: usize, min_ns: f64, warm_ns: f64) !f64 {
    const loss = try std.heap.page_allocator.alloc(f32, t.population());
    defer std.heap.page_allocator.free(loss);
    const warm_target = @max(min_ns / 2, warm_ns);
    var k: usize = 1;
    var warm: f64 = 0;
    while (warm < warm_target and k < 1 << 16) : (k *= 2) warm += try timed(io, t, k, batch, loss);
    k = 1;
    while (true) : (k *= 2) {
        const one = try timed(io, t, k, batch, loss);
        const two = try timed(io, t, 2 * k, batch, loss);
        if (two >= min_ns or k >= 1 << 15) {
            // Noise can make the slope tiny or negative on very short runs.
            return @max(two - one, two / 4) / @as(f64, @floatFromInt(k));
        }
    }
}

pub const card_warm_ns: f64 = 25e6;

fn timed(io: std.Io, t: *trainer.Trainer, k: usize, batch: usize, loss: []f32) !f64 {
    switch (t.*) {
        .vk => |*v| v.steps_per_submit = k,
        .cpu => {},
    }
    const t0 = std.Io.Clock.awake.now(io);
    try t.train(k, batch, loss);
    return @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
}

/// Trains a throwaway copy of the job on each backend for about `min_ns`
/// (after warm-up) and reports the time per step. The data is the job's own.
pub fn trial(gpa: Allocator, io: std.Io, pool: *cpu.Pool, dev: *vulkan.Device, s: Spec, pop: usize, batch: usize, x: []const f32, y: []const f32, rows: usize, min_ns: f64) !Trial {
    const lr = try gpa.alloc(f32, pop);
    defer gpa.free(lr);
    @memset(lr, 1e-3);
    var out: Trial = undefined;
    inline for (.{ Backend.cpu, Backend.vk }) |b| skip: {
        // A job the card cannot train (unshared blocks, volumes) never goes there.
        if (b == .vk and !vk_trainer.Trainer.supports(s)) {
            out.gpu_ns = std.math.inf(f64);
            break :skip;
        }
        var t: trainer.Trainer = try .init(gpa, io, s, lr, 1, .{ .backend = b, .pool = pool, .device = dev });
        defer t.deinit();
        try t.setData(x, y, rows);
        const ns = try perStep(io, &t, batch, min_ns);
        if (b == .cpu) out.cpu_ns = ns else out.gpu_ns = ns;
    }
    return out;
}

/// A key naming a job's shape: layers, loss, population and batch. Caller
/// frees.
pub fn key(gpa: Allocator, s: Spec, pop: usize, batch: usize) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(gpa);
    errdefer w.deinit();
    try w.writer.print("{d}", .{s.inputs});
    for (s.layers) |l| {
        try w.writer.print("-{d}{s}", .{ l.width, @tagName(l.act)[0..1] });
        // A block's cost and where it can run depend on its window, mask
        // and sharing, not its width alone (3x3 and 5x5 blocks of the same
        // width once shared one trial; unshared ones cannot run on the card).
        if (l.conv) |cv| {
            try w.writer.print("c{d}k{d}m{x}{s}", .{ cv.channels, cv.k, cv.mask orelse 0, if (cv.shared) "" else "u" });
            // Solid windows only, so flat keys (and cached trials) are unchanged.
            if (cv.kd != 1) try w.writer.print("z{d}", .{cv.kd});
            if (cv.hub) try w.writer.writeAll("h");
        }
    }
    // A volume's depth: the same width can be a flat board or a volume.
    if (s.grid) |g| if (g.d != 1) try w.writer.print("|d{d}", .{g.d});
    switch (s.loss) {
        .mse => try w.writer.writeAll("|mse"),
        .softmax_groups => |g| try w.writer.print("|sm{d}", .{g.len}),
    }
    try w.writer.print("|P{d}|B{d}", .{ pop, batch });
    return w.toOwnedSlice();
}

/// Trials by job key, kept in a text file: `key cpu_ns gpu_ns` per line.
pub const Cache = struct {
    gpa: Allocator,
    map: std.array_hash_map.String(Trial) = .empty,

    pub fn init(gpa: Allocator) Cache {
        return .{ .gpa = gpa };
    }

    pub fn deinit(c: *Cache) void {
        for (c.map.keys()) |k| c.gpa.free(k);
        c.map.deinit(c.gpa);
    }

    pub fn get(c: *const Cache, k: []const u8) ?Trial {
        return c.map.get(k);
    }

    /// Stores a copy of `k`.
    pub fn put(c: *Cache, k: []const u8, t: Trial) !void {
        const r = try c.map.getOrPut(c.gpa, k);
        if (!r.found_existing) {
            r.key_ptr.* = c.gpa.dupe(u8, k) catch |err| {
                _ = c.map.pop();
                return err;
            };
        }
        r.value_ptr.* = t;
    }

    pub fn write(c: *const Cache, w: *std.Io.Writer) !void {
        try w.writeAll("# zneuro placement trials: key cpu_ns_per_step gpu_ns_per_step\n");
        for (c.map.keys(), c.map.values()) |k, t| try w.print("{s} {d} {d}\n", .{ k, t.cpu_ns, t.gpu_ns });
    }

    /// Adds the entries of a file written by `write`.
    pub fn parse(c: *Cache, text: []const u8) !void {
        var lines = std.mem.tokenizeAny(u8, text, "\r\n");
        while (lines.next()) |line| {
            if (line[0] == '#') continue;
            var it = std.mem.tokenizeScalar(u8, line, ' ');
            const k = it.next() orelse return error.BadCache;
            const cpu_ns = try std.fmt.parseFloat(f64, it.next() orelse return error.BadCache);
            const gpu_ns = try std.fmt.parseFloat(f64, it.next() orelse return error.BadCache);
            if (it.next() != null) return error.BadCache;
            try c.put(k, .{ .cpu_ns = cpu_ns, .gpu_ns = gpu_ns });
        }
    }
};

/// A network shape used to check placement.
pub const Shape = struct {
    inputs: u32,
    hidden: u32,
    depth: u32,
    outputs: u32,
    pop: usize,
    batch: usize,

    pub fn spec(sh: Shape, buf: []spec_mod.Layer) Spec {
        for (buf[0..sh.depth]) |*l| l.* = .{ .width = sh.hidden, .act = .relu };
        buf[sh.depth] = .{ .width = sh.outputs, .act = .identity };
        return .{ .inputs = sh.inputs, .layers = buf[0 .. sh.depth + 1], .loss = .mse };
    }
};

/// Shapes on both sides of the crossover, for `zneuro place`.
pub const check_grid = [_]Shape{
    .{ .inputs = 64, .hidden = 64, .depth = 1, .outputs = 8, .pop = 1, .batch = 32 },
    .{ .inputs = 96, .hidden = 128, .depth = 2, .outputs = 64, .pop = 1, .batch = 64 },
    .{ .inputs = 96, .hidden = 128, .depth = 2, .outputs = 64, .pop = 16, .batch = 64 },
    .{ .inputs = 200, .hidden = 200, .depth = 2, .outputs = 20, .pop = 4, .batch = 128 },
    .{ .inputs = 32, .hidden = 64, .depth = 2, .outputs = 2, .pop = 512, .batch = 32 },
    .{ .inputs = 384, .hidden = 384, .depth = 2, .outputs = 384, .pop = 1, .batch = 512 },
    .{ .inputs = 24, .hidden = 48, .depth = 3, .outputs = 6, .pop = 128, .batch = 64 },
    .{ .inputs = 16, .hidden = 32, .depth = 2, .outputs = 4, .pop = 1024, .batch = 64 },
    .{ .inputs = 128, .hidden = 1024, .depth = 2, .outputs = 128, .pop = 1, .batch = 256 },
    .{ .inputs = 512, .hidden = 512, .depth = 3, .outputs = 512, .pop = 1, .batch = 256 },
};

test "a trial chooses by total time, counting what the card costs to open" {
    const t: Trial = .{ .cpu_ns = 3.5e6, .gpu_ns = 1.8e6 };
    try std.testing.expectEqual(Backend.vk, t.choose(1000, 0));
    try std.testing.expectEqual(Backend.vk, t.choose(1000, 100e6));
    // A short job does not pay for opening the card.
    try std.testing.expectEqual(Backend.cpu, t.choose(10, 100e6));
    const small: Trial = .{ .cpu_ns = 100e3, .gpu_ns = 210e3 };
    try std.testing.expectEqual(Backend.cpu, small.choose(1_000_000, 0));
}

test "keys tell shapes apart and the cache survives a round trip" {
    const a = std.testing.allocator;
    var layers: [8]spec_mod.Layer = undefined;
    const s1 = (Shape{ .inputs = 96, .hidden = 128, .depth = 2, .outputs = 64, .pop = 1, .batch = 64 }).spec(&layers);
    const k1 = try key(a, s1, 1, 64);
    defer a.free(k1);
    const k2 = try key(a, s1, 16, 64);
    defer a.free(k2);
    try std.testing.expectEqualStrings("96-128r-128r-64i|mse|P1|B64", k1);
    try std.testing.expect(!std.mem.eql(u8, k1, k2));

    var c: Cache = .init(a);
    defer c.deinit();
    try c.put(k1, .{ .cpu_ns = 100e3, .gpu_ns = 210e3 });
    try c.put(k2, .{ .cpu_ns = 1.5e6, .gpu_ns = 2.5e6 });
    try c.put(k1, .{ .cpu_ns = 101e3, .gpu_ns = 209e3 });
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    try c.write(&buf.writer);
    var back: Cache = .init(a);
    defer back.deinit();
    try back.parse(buf.written());
    try std.testing.expectEqual(@as(usize, 2), back.map.count());
    try std.testing.expectEqual(Trial{ .cpu_ns = 101e3, .gpu_ns = 209e3 }, back.get(k1).?);
    try std.testing.expectError(error.BadCache, back.parse("k 1\n"));
}
