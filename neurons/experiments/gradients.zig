// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Each tool as a gradient, not a switch: one knob at a time swept over a
//! range of values from the baseline (ReLU 64,64, Adam lr 0.003, batch 64,
//! at most 30,000 steps, patience 20 as measured; the default is now 50),
//! against every challenge, 3 seeds.
//! Per knob, a table of values by problem, the best value per problem in
//! bold; then each problem's best value of every knob. Runs go through
//! `challenges.runMany` (zneuro.runner: CPU threads and the card).
//!
//!   zig build experiments, then:
//!   zig-out/bin/gradients [KNOB]        one knob (part of its name) or all
//!   zig-out/bin/gradients matrix        every option against the baseline,
//!                                       marked better / worse (matrix.zig)
//!   zig-out/bin/gradients combo [dry]   speed x accuracy, settings combined,
//!                                       saved to docs/history (combo.zig)

const std = @import("std");
const zn = @import("zneuro");
const combo = @import("combo.zig");
const matrix = @import("matrix.zig");

test {
    _ = combo;
    _ = matrix;
}
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

pub const problems = [_]ch.Challenge{
    .{ .kind = .spirals, .level = 3 },
    .{ .kind = .spirals, .level = 8 },
    .{ .kind = .maze, .level = 8 },
    .{ .kind = .maze, .level = 16 },
    .{ .kind = .galaxy, .level = 2 },
    .{ .kind = .galaxy, .level = 8 },
    .{ .kind = .noisy, .level = 3 },
    .{ .kind = .smooth, .level = 20 },
};

pub const base: Recipe = .{ .steps = 30_000, .batch = 64, .patience = 20 };

const Knob = struct {
    name: []const u8,
    values: []const f64,
    /// Names for the values, when they are choices rather than amounts.
    labels: ?[]const []const u8 = null,
    /// The baseline's value (marked in the table).
    at_base: f64,
    apply: *const fn (*Recipe, f64) void,
};

const widths = [_][8]u32{ @splat(16), @splat(32), @splat(64), @splat(128), @splat(256) };

fn setFourier(r: *Recipe, v: f64) void {
    r.fourier = @trunc(v);
}
fn setWidth(r: *Recipe, v: f64) void {
    const w: u32 = @trunc(v);
    r.layers = switch (w) {
        16 => widths[0][0..2],
        32 => widths[1][0..2],
        64 => widths[2][0..2],
        128 => widths[3][0..2],
        else => widths[4][0..2],
    };
}
fn setDepth(r: *Recipe, v: f64) void {
    const d: usize = @trunc(v);
    r.layers = widths[2][0..d];
}
fn setLr(r: *Recipe, v: f64) void {
    r.lr = @floatCast(v);
}
fn setDecay(r: *Recipe, v: f64) void {
    r.optimizer.weight_decay = @floatCast(v);
}
fn setDropout(r: *Recipe, v: f64) void {
    r.optimizer.dropout = @floatCast(v);
}
fn setEnsemble(r: *Recipe, v: f64) void {
    r.ensemble = @trunc(v);
}
fn setPatience(r: *Recipe, v: f64) void {
    r.patience = @trunc(v);
}
fn setBatch(r: *Recipe, v: f64) void {
    r.batch = @trunc(v);
}
/// The batch at equal compute: every run may see as many rows as the base
/// (30,000 steps of 64), and checks come after the same number of rows, so
/// patience means the same amount of data.
fn setBatchEqual(r: *Recipe, v: f64) void {
    r.batch = @trunc(v);
    r.steps = base.steps * base.batch / r.batch;
    r.check_every = @max(1, base.check_every * base.batch / r.batch);
}

/// Wall shapes: the same kind of layer, stacked in different profiles.
const shapes = [_][]const u32{
    &.{ 64, 64 },
    &.{ 96, 96, 96 },
    &.{ 256, 64, 16 },
    &.{ 16, 64, 256 },
    &.{ 32, 128, 32 },
    &.{ 128, 16, 128 },
    &.{ 128, 128, 128, 128 },
    &.{ 256, 128, 64, 32 },
};
const shape_names = [_][]const u8{
    "even 64,64 (base)",
    "even 96,96,96",
    "funnel 256,64,16",
    "widening 16,64,256",
    "diamond 32,128,32",
    "hourglass 128,16,128",
    "even 128x4",
    "funnel 256,128,64,32",
};
fn setShape(r: *Recipe, v: f64) void {
    const i: usize = @trunc(v);
    r.layers = shapes[i];
}

const knobs = [_]Knob{
    .{ .name = "fourier bands", .values = &.{ 0, 1, 2, 3, 4, 6, 8 }, .at_base = 0, .apply = setFourier },
    .{ .name = "width (2 layers)", .values = &.{ 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setWidth },
    .{ .name = "depth (width 64)", .values = &.{ 1, 2, 3, 4, 6 }, .at_base = 2, .apply = setDepth },
    .{ .name = "learning rate", .values = &.{ 0.0003, 0.001, 0.003, 0.01, 0.03 }, .at_base = 0.003, .apply = setLr },
    .{ .name = "weight decay", .values = &.{ 0, 0.01, 0.03, 0.1, 0.3, 1, 3 }, .at_base = 0, .apply = setDecay },
    .{ .name = "dropout", .values = &.{ 0, 0.05, 0.1, 0.2, 0.3, 0.5 }, .at_base = 0, .apply = setDropout },
    .{ .name = "ensemble", .values = &.{ 1, 2, 4, 8 }, .at_base = 1, .apply = setEnsemble },
    .{ .name = "patience (checks of 100 steps)", .values = &.{ 1, 3, 10, 20, 50 }, .at_base = 20, .apply = setPatience },
    .{ .name = "batch", .values = &.{ 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setBatch },
    .{ .name = "batch at equal compute", .values = &.{ 8, 16, 32, 64, 128, 256 }, .at_base = 64, .apply = setBatchEqual },
    .{ .name = "layer shape", .values = &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, .labels = &shape_names, .at_base = -1, .apply = setShape },
};

const seeds = 3;

/// One run: knob, value, problem, seed.
const Run = struct { knob: usize, value: usize, problem: usize, seed: usize };
const Result = struct { value: f64 = std.math.nan(f64), secs: f64 = 0 };


pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const out = &w.interface;
    const args = try init.minimal.args.toSlice(arena);
    const only: ?[]const u8 = if (args.len > 1) args[1] else null;
    if (only) |o| if (std.mem.eql(u8, o, "combo")) {
        if (args.len > 3 or (args.len == 3 and !std.mem.eql(u8, args[2], "dry"))) return usage(out);
        return combo.run(init, out, args.len == 3);
    };
    if (only) |o| if (std.mem.eql(u8, o, "matrix")) {
        if (args.len > 2) return usage(out);
        try matrix.run(init, out);
        return out.flush();
    };
    if (args.len > 2) return usage(out);

    var runs: std.ArrayList(Run) = .empty;
    for (knobs, 0..) |k, ki| {
        if (only) |o| if (std.mem.find(u8, k.name, o) == null) continue;
        for (0..k.values.len) |vi| for (0..problems.len) |pi| for (0..seeds) |s| {
            try runs.append(arena, .{ .knob = ki, .value = vi, .problem = pi, .seed = s });
        };
    }
    if (runs.items.len == 0) return usage(out);
    const sets = try arena.alloc(ch.Set, problems.len);
    for (sets, problems) |*s, p| s.* = try ch.make(arena, p);
    // Runs are seed-innermost: job j, seed s is run j * seeds + s.
    const jobs = try arena.alloc(ch.Job, runs.items.len / seeds);
    for (jobs, 0..) |*j, ji| {
        const run = runs.items[ji * seeds];
        const k = knobs[run.knob];
        var r = base;
        k.apply(&r, k.values[run.value]);
        r.seed = 100;
        j.* = .{ .recipe = r, .set = &sets[run.problem] };
    }
    const outcomes = try arena.alloc(ch.Outcome, runs.items.len);
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);
    const stats = try ch.runMany(gpa, init.io, jobs, seeds, outcomes, .{ .device = dev });
    const wall = stats.wall_s;
    const job = .{ .results = try arena.alloc(Result, runs.items.len) };
    for (job.results, outcomes, runs.items) |*res, o, run| {
        // Mazes are scored by pixel centres.
        res.* = if (o.ok) .{ .value = if (problems[run.problem].kind == .maze) o.score.pixels else o.score.value, .secs = o.secs } else .{};
    }

    // Means by [knob][value][problem].
    const Cell = struct { sum: f64 = 0, n: usize = 0, secs: f64 = 0 };
    var cells: [knobs.len][8][problems.len]Cell = @splat(@splat(@splat(.{})));
    for (runs.items, job.results) |run, res| {
        const c = &cells[run.knob][run.value][run.problem];
        c.sum += res.value;
        c.secs += res.secs;
        c.n += 1;
    }
    const mean = struct {
        fn f(c: Cell) f64 {
            return c.sum / @as(f64, @floatFromInt(c.n));
        }
    }.f;

    try out.print("# Gradients: each tool swept against every problem\n\nspirals = share right, maze = pixel centres right (higher is better); galaxy, noisy, smooth = share of the variance explained (higher is better everywhere). Mean of {d} seeds. Bold: the best value for that problem; (base): the baseline's value.\n", .{seeds});
    var best: [knobs.len][problems.len]usize = undefined;
    for (knobs, 0..) |k, ki| {
        if (cells[ki][0][0].n == 0) continue;
        for (0..problems.len) |pi| {
            var b: usize = 0;
            for (0..k.values.len) |vi| {
                const better = mean(cells[ki][vi][pi]) > mean(cells[ki][b][pi]);
                if (better) b = vi;
            }
            best[ki][pi] = b;
        }
        try out.print("\n## {s}\n\n| value |", .{k.name});
        for (problems) |p| try out.print(" {t} {d} |", .{ p.kind, p.level });
        try out.print(" s per run |\n| ---: |", .{});
        for (problems) |_| try out.print(" ---: |", .{});
        try out.print(" ---: |\n", .{});
        for (k.values, 0..) |v, vi| {
            if (k.labels) |l| try out.print("| {s} |", .{l[vi]}) else try out.print("| {d}{s} |", .{ v, if (v == k.at_base) " (base)" else "" });
            var secs: f64 = 0;
            for (0..problems.len) |pi| {
                const c = cells[ki][vi][pi];
                secs += c.secs / @as(f64, @floatFromInt(c.n));
                if (best[ki][pi] == vi) try out.print(" **{d:.4}** |", .{mean(c)}) else try out.print(" {d:.4} |", .{mean(c)});
            }
            try out.print(" {d:.1} |\n", .{secs / problems.len});
        }
    }

    try out.print("\n## Best value of each knob, per problem\n\n| knob |", .{});
    for (problems) |p| try out.print(" {t} {d} |", .{ p.kind, p.level });
    try out.print("\n| --- |", .{});
    for (problems) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (knobs, 0..) |k, ki| {
        if (cells[ki][0][0].n == 0) continue;
        try out.print("| {s} |", .{k.name});
        for (0..problems.len) |pi| {
            if (k.labels) |l| try out.print(" {s} |", .{l[best[ki][pi]]}) else try out.print(" {d} |", .{k.values[best[ki][pi]]});
        }
        try out.print("\n", .{});
    }
    try out.print("\n{d} runs ({d} on the card in {d} populations), {d:.1} s wall plus {d:.1} s of placement trials (zneuro.runner)\n", .{ runs.items.len, stats.card_runs, stats.card_groups, wall, stats.trial_s });
    try out.flush();
}

/// Prints how to run it and exits with status 2 (an unknown argument, or a
/// KNOB that names no knob).
fn usage(out: *std.Io.Writer) !void {
    try out.print("usage: gradients [KNOB | matrix | combo [dry]]\nKNOB: part of a knob's name, one of:", .{});
    for (knobs) |k| try out.print(" \"{s}\"", .{k.name});
    try out.print("\n", .{});
    try out.flush();
    std.process.exit(2);
}
