// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Base's pool against zstrata's, on the same jobs (decision D3; docs/PLAN.md section 8,
//! LATER-D3 P1). Both have one design (zstrata's started as zarbor's), so the question is whether
//! their few differences cost or gain anything that can be measured.
//!
//! Four jobs, each a round shape tree building or a network really submits:
//!   empty    a round whose task does nothing: the barrier alone
//!   short    16,384 rows into a 256-bin histogram per worker: one small node
//!   memory   a sum over 64 MiB of f32: a round bound by memory, not by the pool
//!   wake     one empty round after 2 ms idle, when every helper sleeps
//!
//! One program per pool (`bench-pools-base`, `bench-pools-zstrata`: this file with the module
//! `contender` pointed at one or the other), run in turn: base, zstrata, base again. The second
//! base run is the noise floor: the same program measured twice.
//!
//! Why not both pools in one program: tried first, and whichever pool was compiled second came
//! out 6 to 19% slower on the short rounds, base's too when the two were swapped. The two pools
//! compile to the same instructions; the second copy of them only sat elsewhere in the binary
//! (docs/measurements.md).
//!
//! Run: zig build bench-pools -Doptimize=ReleaseFast

const std = @import("std");
const linux = std.os.linux;
const Pool = @import("contender").Pool;

fn now() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn idle(ns: u32) void {
    const ts: linux.timespec = .{ .sec = 0, .nsec = ns };
    _ = linux.nanosleep(&ts, null);
}

const Empty = struct {
    fn run(_: *anyopaque, _: usize, _: usize, _: usize) void {}
};

const max_workers = 16;

const Short = struct {
    bins: []const u8,
    hist: [max_workers][256]u32 align(64) = @splat(@splat(0)),
    fn run(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
        const self: *Short = @ptrCast(@alignCast(ctx));
        const h = &self.hist[worker];
        for (self.bins[begin..end]) |b| h[b] +%= 1;
    }
};

const Memory = struct {
    values: []const f32,
    sum: [max_workers]Padded = @splat(.{}),
    const Padded = struct { v: f64 align(64) = 0 };
    fn run(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
        const self: *Memory = @ptrCast(@alignCast(ctx));
        var s: f64 = 0;
        for (self.values[begin..end]) |v| s += v;
        self.sum[worker].v += s;
    }
};

const Job = enum { empty, short, memory, wake };
const trials = 15;

/// Nanoseconds per round of `job` on `pool`.
fn time(pool: *Pool, job: Job, short: *Short, memory: *Memory) f64 {
    var e: u8 = 0;
    switch (job) {
        .empty => {
            const reps = 20_000;
            const t0 = now();
            for (0..reps) |_| pool.parallelFor(100_000, &e, Empty.run, 1);
            return @as(f64, @floatFromInt(now() - t0)) / reps;
        },
        .short => {
            const reps = 5_000;
            const t0 = now();
            for (0..reps) |_| pool.parallelFor(short.bins.len, short, Short.run, 1024);
            return @as(f64, @floatFromInt(now() - t0)) / reps;
        },
        .memory => {
            const reps = 20;
            const t0 = now();
            for (0..reps) |_| pool.parallelFor(memory.values.len, memory, Memory.run, 4096);
            return @as(f64, @floatFromInt(now() - t0)) / reps;
        },
        .wake => {
            const reps = 200;
            var total: u64 = 0;
            for (0..reps) |_| {
                idle(2_000_000);
                const t0 = now();
                pool.parallelFor(100_000, &e, Empty.run, 1);
                total += now() - t0;
            }
            return @as(f64, @floatFromInt(total)) / reps;
        },
    }
}

const Stat = struct { median: f64, low: f64, high: f64 };

fn stat(xs: *[trials]f64) Stat {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return .{ .median = xs[trials / 2], .low = xs[0], .high = xs[trials - 1] };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var buf: [4096]u8 = undefined;
    var fw = std.Io.File.stdout().writerStreaming(init.io, &buf);
    const out = &fw.interface;

    var prng = std.Random.DefaultPrng.init(1);
    const bins = try gpa.alloc(u8, 16_384);
    defer gpa.free(bins);
    prng.random().bytes(bins);
    const values = try gpa.alloc(f32, 16 << 20);
    defer gpa.free(values);
    for (values) |*v| v.* = prng.random().float(f32);
    const short = try gpa.create(Short);
    defer gpa.destroy(short);
    short.* = .{ .bins = bins };
    const memory = try gpa.create(Memory);
    defer gpa.destroy(memory);
    memory.* = .{ .values = values };

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const name = if (args.len > 1) args[1] else "pool";
    try out.print("# ns per round: median, lowest, highest of {d} trials\n", .{trials});
    for ([_]u32{ 2, 4, 8, 16 }) |threads| {
        const pool = try Pool.init(gpa, threads);
        defer pool.deinit();
        for (std.enums.values(Job)) |job| {
            var x: [trials]f64 = undefined;
            _ = time(pool, job, short, memory); // warm
            for (&x) |*v| v.* = time(pool, job, short, memory);
            const s = stat(&x);
            try out.print("{s:<8} {s:<7} {d:>3} {d:>10.0} {d:>10.0} {d:>10.0}\n", .{ name, @tagName(job), threads, s.median, s.low, s.high });
            try out.flush();
        }
    }
}
