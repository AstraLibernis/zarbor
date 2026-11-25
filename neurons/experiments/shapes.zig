// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Harder pictures to learn, each a ladder from easy to hard, each scored
//! against the exact picture on test points never trained on.
//!
//! - spirals: A arms, three turns each; which arm is a point on (A classes).
//! - maze: a perfect maze of G×G cells drawn as (2G+1)² pixels; wall or
//!   open at a point. Also scored by redrawing: the share of pixel centres
//!   right, and whether every pixel is right (the maze rebuilt exactly).
//! - galaxy: brightness of a bulge plus two log-spiral arms winding W times;
//!   error as a share of the brightness variance (0 perfect, 1 = knowing
//!   only the mean).
//!
//!   zig build shapes -Doptimize=ReleaseFast

const std = @import("std");
const zn = @import("zneuro");
const Allocator = std.mem.Allocator;

const Kind = enum { spirals, maze, galaxy };

const Problem = struct {
    kind: Kind,
    /// spirals: arms; maze: cells per side; galaxy: windings x 2.
    level: u32,
};

const problems = [_]Problem{
    .{ .kind = .spirals, .level = 2 },
    .{ .kind = .spirals, .level = 3 },
    .{ .kind = .spirals, .level = 5 },
    .{ .kind = .spirals, .level = 8 },
    .{ .kind = .maze, .level = 4 },
    .{ .kind = .maze, .level = 8 },
    .{ .kind = .maze, .level = 16 },
    .{ .kind = .maze, .level = 32 },
    .{ .kind = .galaxy, .level = 1 },
    .{ .kind = .galaxy, .level = 2 },
    .{ .kind = .galaxy, .level = 4 },
    .{ .kind = .galaxy, .level = 8 },
};

const Setting = struct {
    name: []const u8,
    layers: []const u32,
    act: zn.spec.Activation = .relu,
    schedule: zn.fit.Schedule = .constant,
    /// Fourier features: the inputs become sin and cos of π·2^f·x for
    /// f = 0..fourier-1, per coordinate (0: the raw coordinates).
    fourier: u32 = 0,
};

fn featureCount(st: Setting) u32 {
    return if (st.fourier == 0) 2 else 4 * st.fourier;
}

fn featurize(st: Setting, x: []const f32, out: []f32) void {
    if (st.fourier == 0) {
        @memcpy(out[0..2], x[0..2]);
        return;
    }
    var at: usize = 0;
    for (x[0..2]) |v| {
        for (0..st.fourier) |f| {
            const a = std.math.pi * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(f))) * v;
            out[at] = @sin(a);
            out[at + 1] = @cos(a);
            at += 2;
        }
    }
}

fn featurizeAll(gpa: Allocator, st: Setting, x: []const f32, rows: usize) ![]f32 {
    const w = featureCount(st);
    const out = try gpa.alloc(f32, rows * w);
    for (0..rows) |r| featurize(st, x[r * 2 ..][0..2], out[r * w ..][0..w]);
    return out;
}

const settings = [_]Setting{
    .{ .name = "relu 64,64", .layers = &.{ 64, 64 } },
    .{ .name = "relu 128x3", .layers = &.{ 128, 128, 128 } },
    .{ .name = "relu 128x3 + cosine", .layers = &.{ 128, 128, 128 }, .schedule = .{ .cosine = .{} } },
    .{ .name = "softplus 128x3 + cosine", .layers = &.{ 128, 128, 128 }, .act = .softplus, .schedule = .{ .cosine = .{} } },
    .{ .name = "relu 256x4 + cosine", .layers = &.{ 256, 256, 256, 256 }, .schedule = .{ .cosine = .{} } },
    .{ .name = "fourier 6 + relu 128x3 + cosine", .layers = &.{ 128, 128, 128 }, .schedule = .{ .cosine = .{} }, .fourier = 6 },
    .{ .name = "fourier 8 + relu 256x4 + cosine", .layers = &.{ 256, 256, 256, 256 }, .schedule = .{ .cosine = .{} }, .fourier = 8 },
};

const seeds = 3;
const steps = 30_000;
const batch = 64;
const train_rows = 20_000;
const test_rows = 5000;

const Data = struct {
    x: []f32,
    y: []f32,
    tx: []f32,
    ty: []f32,
    outputs: u32,
    /// maze only: pixel walls, row-major, side px.
    walls: []bool = &.{},
    px: u32 = 0,
};

fn spiralPoint(r: std.Random, arms: u32, x: []f32, y: []f32) void {
    const a = r.uintLessThan(u32, arms);
    const t = r.float(f32);
    const ang = t * 3 * 2 * std.math.pi + 2 * std.math.pi * @as(f32, @floatFromInt(a)) / @as(f32, @floatFromInt(arms));
    x[0] = t * @cos(ang);
    x[1] = t * @sin(ang);
    @memset(y, 0);
    y[a] = 1;
}

/// A perfect maze by depth-first carving (fixed seed); walls[py * px + px_].
fn makeMaze(gpa: Allocator, g: u32) ![]bool {
    const px = 2 * g + 1;
    const walls = try gpa.alloc(bool, px * px);
    @memset(walls, true);
    const seen = try gpa.alloc(bool, g * g);
    defer gpa.free(seen);
    @memset(seen, false);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(77);
    const r = prng.random();
    try stack.append(gpa, 0);
    seen[0] = true;
    walls[1 * px + 1] = false;
    while (stack.items.len > 0) {
        const c = stack.items[stack.items.len - 1];
        const cx = c % g;
        const cy = c / g;
        var opts: [4]u32 = undefined;
        var n: usize = 0;
        const dirs = [_][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
        for (dirs, 0..) |d, k| {
            const nx = @as(i32, @intCast(cx)) + d[0];
            const ny = @as(i32, @intCast(cy)) + d[1];
            if (nx < 0 or ny < 0 or nx >= g or ny >= g) continue;
            if (seen[@as(u32, @intCast(ny)) * g + @as(u32, @intCast(nx))]) continue;
            opts[n] = @intCast(k);
            n += 1;
        }
        if (n == 0) {
            _ = stack.pop();
            continue;
        }
        const d = dirs[opts[r.uintLessThan(usize, n)]];
        const nx: u32 = @intCast(@as(i32, @intCast(cx)) + d[0]);
        const ny: u32 = @intCast(@as(i32, @intCast(cy)) + d[1]);
        seen[ny * g + nx] = true;
        walls[(2 * ny + 1) * px + 2 * nx + 1] = false;
        walls[(cy + ny + 1) * px + cx + nx + 1] = false;
        try stack.append(gpa, ny * g + nx);
    }
    return walls;
}

fn mazeLabel(walls: []const bool, px: u32, x: []const f32, y: []f32) void {
    const pf: f32 = @floatFromInt(px);
    const ix: u32 = @min(px - 1, @as(u32, @trunc((x[0] + 1) * 0.5 * pf)));
    const iy: u32 = @min(px - 1, @as(u32, @trunc((x[1] + 1) * 0.5 * pf)));
    const wall = walls[iy * px + ix];
    y[0] = if (wall) 1 else 0;
    y[1] = if (wall) 0 else 1;
}

fn galaxy(windings: f32, x: []const f32) f32 {
    const r = @sqrt(x[0] * x[0] + x[1] * x[1]);
    const th = std.math.atan2(x[1], x[0]);
    const bulge = @exp(-r / 0.12);
    // Log spiral: arm angle grows by 2π·windings from r = 0.05 to 1.
    const b = @log(20.0) / (2 * std.math.pi * windings);
    const phase = th - @log(@max(r, 1e-3) / 0.05) / b;
    const c = 0.5 + 0.5 * @cos(2 * phase); // two arms
    const arm = c * c * c * c * @exp(-r / 0.6) * (1 - @exp(-r / 0.08));
    return bulge + arm;
}

fn makeData(gpa: Allocator, p: Problem) !Data {
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    const outs: u32 = switch (p.kind) {
        .spirals => p.level,
        .maze => 2,
        .galaxy => 1,
    };
    var d: Data = .{ .x = try gpa.alloc(f32, train_rows * 2), .y = try gpa.alloc(f32, train_rows * outs), .tx = try gpa.alloc(f32, test_rows * 2), .ty = try gpa.alloc(f32, test_rows * outs), .outputs = outs };
    if (p.kind == .maze) {
        d.walls = try makeMaze(gpa, p.level);
        d.px = 2 * p.level + 1;
    }
    for ([_]bool{ false, true }) |is_test| {
        const n: usize = if (is_test) test_rows else train_rows;
        const xs = if (is_test) d.tx else d.x;
        const ys = if (is_test) d.ty else d.y;
        for (0..n) |i| {
            const xr = xs[i * 2 ..][0..2];
            const yr = ys[i * outs ..][0..outs];
            switch (p.kind) {
                .spirals => spiralPoint(r, p.level, xr, yr),
                .maze => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    mazeLabel(d.walls, d.px, xr, yr);
                },
                .galaxy => {
                    for (xr) |*v| v.* = r.float(f32) * 2 - 1;
                    yr[0] = galaxy(@as(f32, @floatFromInt(p.level)) / 2, xr);
                },
            }
        }
    }
    return d;
}

const Result = struct { score: f64 = std.math.nan(f64), pixels: f64 = 0, exact: bool = false, steps: usize = 0, secs: f64 = 0 };

fn argmax(v: []const f32) usize {
    var best: usize = 0;
    for (v, 0..) |x, i| if (x > v[best]) {
        best = i;
    };
    return best;
}

const Job = struct {
    gpa: Allocator,
    io: std.Io,
    data: []const Data,
    results: []Result,
    next: std.atomic.Value(usize) = .init(0),
    /// Settings below this index are skipped.
    from: usize = 0,

    fn total(_: *const Job) usize {
        return problems.len * settings.len * seeds;
    }

    fn work(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.total()) return;
            if ((i / seeds) % settings.len < job.from) continue;
            job.results[i] = job.one(i) catch |err| blk: {
                std.log.err("run {d}: {t}", .{ i, err });
                break :blk .{};
            };
        }
    }

    fn one(job: *Job, i: usize) !Result {
        const pi = i / (settings.len * seeds);
        const p = problems[pi];
        const st = settings[(i / seeds) % settings.len];
        const seed: u64 = i % seeds;
        const d = &job.data[pi];
        var layers: [8]zn.spec.Layer = undefined;
        for (st.layers, 0..) |w, l| layers[l] = .{ .width = w, .act = st.act };
        layers[st.layers.len] = .{ .width = d.outputs, .act = .identity };
        const groups = [_]zn.spec.Group{.{ .start = 0, .len = d.outputs }};
        const s: zn.Spec = .{ .inputs = featureCount(st), .layers = layers[0 .. st.layers.len + 1], .loss = if (p.kind == .galaxy) .mse else .{ .softmax_groups = &groups } };

        const x = try featurizeAll(job.gpa, st, d.x, train_rows);
        defer job.gpa.free(x);
        const tx = try featurizeAll(job.gpa, st, d.tx, test_rows);
        defer job.gpa.free(tx);
        const y = try job.gpa.dupe(f32, d.y);
        defer job.gpa.free(y);
        const lr = [_]f32{0.003};
        var t: zn.Trainer = try .init(job.gpa, job.io, s, &lr, 100 + seed, .{ .backend = .cpu });
        defer t.deinit();
        const t0 = std.Io.Clock.awake.now(job.io);
        const rep = try zn.fit.fit(job.gpa, &t, x, y, train_rows, .{ .steps = steps, .batch = batch, .seed = seed, .holdout = 0.1, .schedule = st.schedule, .lr = &lr });
        const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(job.io)).nanoseconds)) / 1e9;

        const params = try job.gpa.alloc(f32, s.paramCount());
        defer job.gpa.free(params);
        try t.readParams(params);
        const acts = try job.gpa.alloc(f32, s.totalWidth());
        defer job.gpa.free(acts);
        const out = try job.gpa.alloc(f32, test_rows * d.outputs);
        defer job.gpa.free(out);
        zn.cpu.forward(s, params, tx, test_rows, out, acts);
        var res: Result = .{ .steps = rep.steps, .secs = secs };
        if (p.kind == .galaxy) {
            var mean: f64 = 0;
            for (d.ty) |v| mean += v;
            mean /= test_rows;
            var err: f64 = 0;
            var vari: f64 = 0;
            for (out, d.ty) |o, v| {
                err += (o - v) * (o - v);
                vari += (v - mean) * (v - mean);
            }
            res.score = err / vari;
        } else {
            var right: f64 = 0;
            for (0..test_rows) |r| {
                if (argmax(out[r * d.outputs ..][0..d.outputs]) == argmax(d.ty[r * d.outputs ..][0..d.outputs])) right += 1;
            }
            res.score = right / test_rows;
        }
        if (p.kind == .maze) {
            // Redraw: the network's answer at every pixel centre.
            const px = d.px;
            var ok: usize = 0;
            var o2: [2]f32 = undefined;
            for (0..px) |iy| for (0..px) |ix| {
                const c = [2]f32{
                    (@as(f32, @floatFromInt(ix)) + 0.5) / @as(f32, @floatFromInt(px)) * 2 - 1,
                    (@as(f32, @floatFromInt(iy)) + 0.5) / @as(f32, @floatFromInt(px)) * 2 - 1,
                };
                var fc: [64]f32 = undefined;
                featurize(st, &c, &fc);
                zn.cpu.forward(s, params, fc[0..featureCount(st)], 1, &o2, acts);
                if ((o2[0] > o2[1]) == d.walls[iy * px + ix]) ok += 1;
            };
            res.pixels = @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(px * px));
            res.exact = ok == px * px;
        }
        return res;
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;

    const data = try arena.alloc(Data, problems.len);
    for (data, problems) |*d, p| d.* = try makeData(arena, p);

    // Optional argument: the first setting to run (0-based; earlier ones
    // are skipped and left out of the tables).
    const args = try init.minimal.args.toSlice(arena);
    const from: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 0;
    var job: Job = .{ .gpa = gpa, .io = init.io, .data = data, .results = try arena.alloc(Result, problems.len * settings.len * seeds), .from = from };
    @memset(job.results, .{});
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const t0 = std.Io.Clock.awake.now(init.io);
    pool.parallelFor(pool.workerCount(), &job, Job.work, 1);
    const wall = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e9;

    for (problems, 0..) |p, pi| {
        if (pi == 0 or problems[pi - 1].kind != p.kind) {
            const what = switch (p.kind) {
                .spirals => "test share right by arm count (chance = 1/arms)",
                .maze => "test share right / pixel centres right / mazes redrawn exactly, by cells per side",
                .galaxy => "test error as a share of the variance (lower is better), by windings",
            };
            try out.print("\n## {t}: {s}\n\n| setting |", .{ p.kind, what });
            var q = pi;
            while (q < problems.len and problems[q].kind == p.kind) : (q += 1) {
                if (p.kind == .galaxy) try out.print(" {d} |", .{@as(f32, @floatFromInt(problems[q].level)) / 2}) else try out.print(" {d} |", .{problems[q].level});
            }
            try out.print(" s per run |\n| --- |", .{});
            q = pi;
            while (q < problems.len and problems[q].kind == p.kind) : (q += 1) try out.print(" ---: |", .{});
            try out.print(" ---: |\n", .{});
            for (settings, 0..) |st, k| {
                if (k < from) continue;
                try out.print("| {s} |", .{st.name});
                var secs: f64 = 0;
                var cnt: f64 = 0;
                q = pi;
                while (q < problems.len and problems[q].kind == p.kind) : (q += 1) {
                    const rs = job.results[(q * settings.len + k) * seeds ..][0..seeds];
                    var sum: f64 = 0;
                    var pix: f64 = 0;
                    var exact: usize = 0;
                    for (rs) |r| {
                        sum += r.score;
                        pix += r.pixels;
                        if (r.exact) exact += 1;
                        secs += r.secs;
                        cnt += 1;
                    }
                    if (p.kind == .maze) {
                        try out.print(" {d:.3} / {d:.3} / {d}of{d} |", .{ sum / seeds, pix / seeds, exact, seeds });
                    } else try out.print(" {d:.4} |", .{sum / seeds});
                }
                try out.print(" {d:.1} |\n", .{secs / cnt});
            }
        }
    }
    try out.print("\n{d} runs, {d:.1} s wall on {d} threads; {d} seeds, at most {d} steps of {d}\n", .{ job.total(), wall, pool.workerCount(), seeds, steps, batch });
    try out.flush();
}
