// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The zneuro command.
//!   train DATA.csv ...   train on any data and save a model
//!   predict MODEL DATA   use a trained model
//!   errors RECORD...     where a model is wrong, from its run records (src/cli/errors.zig)
//!   challenge KIND LEVEL a problem with a known answer, scored (src/cli/challenge.zig)
//!   info                 which GPU it would use
//!   place                trials against long measurements of CPU and card
//!   bench [options]      train a synthetic network, for timing with hyperfine

const std = @import("std");
const version = @import("version");
const zneuro = @import("zneuro");
const cli_args = @import("args");
const Pool = zneuro.cpu.Pool;

const usage =
    \\usage: zneuro train DATA.csv --inputs=N [options]   train on any data (see zneuro train)
    \\       zneuro predict MODEL DATA.csv                 use a trained model
    \\       zneuro errors RECORD_DIR... [options]         where a model is wrong (zneuro errors)
    \\       zneuro challenge KIND LEVEL [train options]   (zneuro challenge lists the kinds)
    \\                                   a known answer, scored (zneuro challenge for details)
    \\       zneuro info
    \\       zneuro --version
    \\       zneuro place [--out=FILE]   short trials vs long measurements of CPU and
    \\                                   card on a grid of shapes; optionally save the trials
    \\       zneuro bench [--backend=ref|cpu|vk] [--threads=T] [--inputs=I] [--hidden=H]
    \\                    [--depth=D] [--outputs=O] [--pop=P] [--batch=B] [--steps=S]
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
    /// Split the steps over this many `train` calls (shows per-call cost).
    calls: usize = 1,
};

pub fn main(init: std.process.Init) !void {
    version.answer(init, "zneuro");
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
    } else if (std.mem.eql(u8, cmd, "place")) {
        var path: ?[]const u8 = null;
        for (argv[2..]) |a| switch (cli_args.parse(a)) {
            .flag => |f| if (std.mem.eql(u8, f.key, "out")) {
                path = f.val;
            } else return usageExit(out, error.UnknownOption),
            .bare => |k| return usageExit(out, if (std.mem.eql(u8, k, "out")) cli_args.missingValue(out, k) else error.UnknownOption),
            .positional => return usageExit(out, error.UnknownOption),
        };
        try place(init, out, path);
    } else if (std.mem.eql(u8, cmd, "train")) {
        @import("train.zig").train(init, out, argv[2..]) catch |e| return usageExit(out, e);
    } else if (std.mem.eql(u8, cmd, "challenge")) {
        @import("challenge.zig").challenge(init, out, argv[2..]) catch |e| return usageExit(out, e);
    } else if (std.mem.eql(u8, cmd, "predict")) {
        @import("predict.zig").predict(init, out, argv[2..]) catch |e| return usageExit(out, e);
    } else if (std.mem.eql(u8, cmd, "errors")) {
        @import("errors.zig").run(init, out, argv[2..]) catch |e| return usageExit(out, e);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        const b = parseBench(out, argv[2..]) catch {
            try out.writeAll(usage);
            return usageExit(out, error.Usage);
        };
        try bench(init.gpa, init.io, arena, out, b);
    } else {
        try out.writeAll(usage);
        return usageExit(out, error.Usage);
    }
}

/// A command line it could not use (the usage is already printed) exits 2,
/// so scripts can tell it from success; any other error goes on up.
fn usageExit(out: *std.Io.Writer, e: anyerror) anyerror!void {
    if (e != error.Usage) return e;
    out.flush() catch {}; // zsnag:ok exiting anyway; stdout may be closed
    std.process.exit(2);
}

fn place(init: std.process.Init, out: *std.Io.Writer, path: ?[]const u8) !void {
    const gpa = init.gpa;
    const io = init.io;
    const pl = zneuro.placement;
    const cores = std.Thread.getCpuCount() catch 1;
    const pool = try Pool.init(gpa, @intCast(@max(1, cores * 9 / 10)));
    defer pool.deinit();
    const dev = try zneuro.vulkan.Device.init(gpa);
    defer dev.deinit(gpa);
    var cache: pl.Cache = .init(gpa);
    defer cache.deinit();

    try out.print("{d} CPU threads, {s}. Per step, device already open.\n", .{ pool.workerCount(), dev.name() });
    try out.writeAll("A short trial (5 ms a backend) against a long measurement (60 ms a backend).\n\n");
    try out.writeAll("shape                          trial CPU   trial card   long CPU   long card  trial picks  long winner\n");
    try out.flush();
    var agree: usize = 0;
    var close: usize = 0;
    var trial_ns: f64 = 0;
    for (pl.check_grid) |sh| {
        var layers: [8]zneuro.spec.Layer = undefined;
        const s = sh.spec(&layers);
        const rows = 2048;
        var prng: std.Random.DefaultPrng = .init(1);
        const x = try gpa.alloc(f32, rows * s.inputs);
        defer gpa.free(x);
        const y = try gpa.alloc(f32, rows * s.outputs());
        defer gpa.free(y);
        for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
        for (y) |*v| v.* = prng.random().float(f32);

        const t0 = std.Io.Clock.awake.now(io);
        const short = try pl.trial(gpa, io, pool, dev, s, sh.pop, sh.batch, x, y, rows, 5e6);
        trial_ns += @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
        const long = try pl.trial(gpa, io, pool, dev, s, sh.pop, sh.batch, x, y, rows, 60e6);
        const pick = short.choose(1000, 0);
        const winner = long.choose(1000, 0);
        const tie = @max(long.gpu_ns, long.cpu_ns) / @min(long.gpu_ns, long.cpu_ns) < 1.15;
        if (pick == winner) agree += 1 else if (tie) close += 1;
        const k = try pl.key(gpa, s, sh.pop, sh.batch);
        defer gpa.free(k);
        try cache.put(k, short);
        try out.print("{d}x{d}x{d}->{d} P={d} B={d}{s}  {d:>8.1} us  {d:>8.1} us  {d:>7.1} us  {d:>8.1} us  {s:>11}  {s:>11}{s}\n", .{
            sh.inputs,          sh.hidden,          sh.depth,          sh.outputs,        sh.pop,         sh.batch,         pad(sh),
            short.cpu_ns / 1e3, short.gpu_ns / 1e3, long.cpu_ns / 1e3, long.gpu_ns / 1e3, @tagName(pick), @tagName(winner), if (pick != winner and tie) "  (within 15%)" else if (pick != winner) "  DISAGREE" else "",
        });
        try out.flush();
    }
    try out.print("\nshort trial agrees with the long measurement on {d}/{d}; disagrees within 15% on {d}. Trials took {d:.2} s in all.\n", .{ agree, pl.check_grid.len, close, trial_ns / 1e9 });
    if (path) |p| {
        var buf: std.Io.Writer.Allocating = .init(gpa);
        defer buf.deinit();
        try cache.write(&buf.writer);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = buf.written() });
        try out.print("trials saved to {s}\n", .{p});
    }
}

fn pad(sh: zneuro.placement.Shape) []const u8 {
    var len: usize = 0;
    for ([_]u64{ sh.inputs, sh.hidden, sh.depth, sh.outputs, sh.pop, sh.batch }) |v| len += std.fmt.count("{d}", .{v});
    const used = len + 12;
    const spaces = "                              ";
    return spaces[0..28 -| used];
}

fn parseBench(out: *std.Io.Writer, args: []const [:0]const u8) !Bench {
    var b: Bench = .{};
    var it: cli_args.SliceIterator = .init(args);
    while (it.next()) |arg| {
        const k, const v = switch (arg) {
            .flag => |f| .{ f.key, f.val },
            // A known key written without its value is told how to write it; anything else is unknown.
            .bare => |k| return if (isBenchKey(k)) cli_args.missingValue(out, k) else error.UnknownOption,
            .positional => return error.UnknownOption,
        };
        if (std.mem.eql(u8, k, "backend")) {
            b.backend = std.meta.stringToEnum(@TypeOf(b.backend), v) orelse return error.BadBackend;
        } else if (std.mem.eql(u8, k, "threads")) {
            b.threads = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "inputs")) {
            b.inputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "hidden")) {
            b.hidden = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "depth")) {
            b.depth = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "outputs")) {
            b.outputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, k, "pop")) {
            b.pop = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "batch")) {
            b.batch = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "steps")) {
            b.steps = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "calls")) {
            b.calls = try std.fmt.parseInt(usize, v, 10);
        } else return error.UnknownOption;
    }
    if (b.depth == 0 or b.pop == 0 or b.batch == 0 or b.calls == 0) return error.BadValue;
    return b;
}

/// True for an option `zneuro bench` takes: each is a field of `Bench`.
fn isBenchKey(k: []const u8) bool {
    inline for (@typeInfo(Bench).@"struct".field_names) |name| {
        if (std.mem.eql(u8, k, name)) return true;
    }
    return false;
}

/// `b.steps` steps spread over `b.calls` calls (the remainder in the first).
fn trainInCalls(t: anytype, b: Bench, loss: []f32) !void {
    const per = b.steps / b.calls;
    for (0..b.calls) |c| {
        const k = if (c == 0) per + b.steps % b.calls else per;
        try t.train(k, b.batch, loss);
    }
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
            try trainInCalls(&t, b, loss);
        },
        .cpu => {
            const pool = try Pool.init(gpa, b.threads);
            defer pool.deinit();
            var t: zneuro.cpu.Trainer = try .init(gpa, s, lr, 1, .{}, pool);
            defer t.deinit();
            t.setData(x, y, rows);
            try trainInCalls(&t, b, loss);
        },
        .vk => {
            const d = try zneuro.vulkan.Device.init(gpa);
            defer d.deinit(gpa);
            var t: zneuro.vk_trainer.Trainer = try .init(gpa, io, d, s, lr, 1, .{});
            defer t.deinit();
            try t.setData(x, y, rows);
            try trainInCalls(&t, b, loss);
        },
    }
    try out.print("{d} params, last loss {d:.5}\n", .{ s.paramCount(), loss[0] });
}
