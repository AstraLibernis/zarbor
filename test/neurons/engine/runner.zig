// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/runner.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("zneuro").spec;
const recipe = @import("zneuro").recipe;
const vulkan = @import("zneuro").vulkan;
const Task = @import("zneuro").runner.Task;
const Pin = @import("zneuro").runner.Pin;
const Stats = @import("zneuro").runner.Stats;
const TaskState = @import("zneuro").runner.TaskState;
const Shared = @import("zneuro").runner.Shared;
const Slot = @import("zneuro").runner.Slot;
const run = @import("zneuro").runner.run;

test "runner: every seed of every task once, the same as a lone run, CPU and card" {
    const a = std.testing.allocator;
    const rows = 160;
    var x: [rows * 2]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(3);
    for (0..rows) |i| {
        x[2 * i] = prng.random().float(f32) * 2 - 1;
        x[2 * i + 1] = prng.random().float(f32) * 2 - 1;
        y[i] = x[2 * i] - x[2 * i + 1] * x[2 * i + 1];
    }
    const base: recipe.Recipe = .{ .layers = &.{ 16, 16 }, .steps = 600, .batch = 16, .check_every = 50, .patience = 3, .holdout = 0.2, .lr = 0.01 };
    var tasks: [4]Task = undefined;
    for (&tasks, 0..) |*t, i| {
        var r = base;
        r.seed = 10 * i;
        r.lr = 0.003 * @as(f32, @floatFromInt(i + 1));
        // An ensemble task: its seeds go one at a time, two networks each.
        if (i == 3) r.ensemble = 2;
        t.* = .{ .recipe = r, .loss = .mse, .raw = &x, .y = &y, .n_in = 2, .n_out = 1, .rows = rows, .seeds = 3 };
    }
    const s = try recipe.specFor(a, base, .mse, 2, 1);
    defer a.free(s.layers);
    const pc = s.paramCount();
    const Out = struct {
        params: [4][3][]f32,
        seen: [4][3]std.atomic.Value(u32),
        card: [4][3]bool,
        fn done(ptr: *anyopaque, ti: usize, si: usize, tr: *const recipe.Trained, on_card: bool) void {
            const o: *@This() = @ptrCast(@alignCast(ptr));
            @memcpy(o.params[ti][si][0..tr.params.len], tr.params);
            o.card[ti][si] = on_card;
            _ = o.seen[ti][si].fetchAdd(1, .monotonic);
        }
    };
    var out: Out = undefined;
    // Room for two networks per seed (the ensemble task).
    const buf = try a.alloc(f32, 12 * 2 * pc);
    defer a.free(buf);
    for (0..4) |ti| for (0..3) |si| {
        out.params[ti][si] = buf[(ti * 3 + si) * 2 * pc ..][0 .. 2 * pc];
        out.seen[ti][si] = .init(0);
    };
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    // As planned; then everything planned for 3 CPU threads with backups
    // forced, so the card steals unstarted work and races every CPU run
    // still going once it is out of work. Either way every seed must land
    // exactly once, as the lone run on the backend of the copy that won.
    for ([_]bool{ true, false }) |card_plan| {
        for (0..4) |ti| for (0..3) |si| out.seen[ti][si].store(0, .monotonic);
        const gain: f64 = if (card_plan) 1 else std.math.inf(f64);
        const st = try run(a, std.testing.io, &tasks, &out, Out.done, .{ .threads = 3, .device = dev, .backup_gain = gain, .card_plan = card_plan });
        try check(a, &tasks, &out, st, dev, &x, &y, rows, pc);
    }
}

test "backups: the card races the run with most time left; the first copy wins once; a reused slot is not claimed" {
    const io = std.testing.io;
    var tasks: [2]Task = undefined;
    for (&tasks) |*t| t.* = .{ .recipe = .{ .steps = 1000 }, .loss = .mse, .raw = &.{}, .y = &.{}, .n_in = 1, .n_out = 1, .rows = 1, .seeds = 1 };
    // Card 1 µs a step (1 ms a run); CPU 10 µs (10 ms a run).
    var state = [_]TaskState{ .{ .cpu_ns = 1e4, .card_ns = 1e3 }, .{ .cpu_ns = 1e4, .card_ns = 1e3 } };
    var slots: [2]Slot = @splat(.{});
    const Noop = struct {
        fn done(_: *anyopaque, _: usize, _: usize, _: *const recipe.Trained, _: bool) void {}
    };
    var dummy: u8 = 0;
    var sh: Shared = .{ .gpa = std.testing.allocator, .io = io, .tasks = &tasks, .state = &state, .card_list = &.{}, .cpu_list = &.{}, .ctx = &dummy, .done = Noop.done, .dev = null, .groups = true, .slots = &slots, .backup_gain = 1 };
    sh.start = std.Io.Clock.awake.now(io);
    // Worker 1's run has more time left than worker 0's.
    for (&slots, 0..) |*s, w| s.* = .{ .active = true, .gen = 1, .claim = .{ .task = w, .first = 0, .count = 1 }, .est_ns = if (w == 1) 1e9 else 5e8 };
    // The idle card keeps looking while CPU runs go on.
    try std.testing.expect(sh.cpuBusy());
    var r1 = sh.pickBackup().?;
    try std.testing.expectEqual(1, r1.n);
    try std.testing.expectEqual(1, r1.slots[0]);
    try std.testing.expect(slots[1].backed_up);
    // The CPU copy finishes first: it wins and cancels the card's copy.
    try std.testing.expect(sh.winCpu(.{ .claim = slots[1].claim, .slot = 1, .gen = 1 }));
    try std.testing.expect(sh.card_cancel.load(.monotonic));
    try std.testing.expect(!sh.winCard(&r1, 0));
    sh.endRace();
    // Next: worker 0. This time the card finishes first and cancels the CPU copy.
    var r0 = sh.pickBackup().?;
    try std.testing.expectEqual(0, r0.slots[0]);
    try std.testing.expect(!sh.card_cancel.load(.monotonic));
    try std.testing.expect(sh.winCard(&r0, 0));
    try std.testing.expect(slots[0].cancel.load(.monotonic));
    try std.testing.expect(!sh.winCpu(.{ .claim = slots[0].claim, .slot = 0, .gen = 1 }));
    sh.endRace();
    // Nothing left to race, and no CPU run left: the card stops looking.
    try std.testing.expectEqual(null, sh.pickBackup());
    try std.testing.expect(!sh.cpuBusy());
    // A backup of a slot's earlier run cannot claim the worker's next run.
    slots[0] = .{ .active = true, .gen = 2, .claim = .{ .task = 0, .first = 0, .count = 1 }, .est_ns = 1e9 };
    try std.testing.expect(!sh.winCard(&r0, 0));
    // A run past its estimate is still raced (a quarter of its time so far
    // is taken as still to go).
    slots[0].est_ns = 0;
    sh.start = .{ .nanoseconds = sh.start.nanoseconds - 1_000_000_000 };
    try std.testing.expectEqual(0, sh.pickBackup().?.slots[0]);
    sh.endRace();
    // Not raced when the card would not finish sooner.
    // (A run just started, 0.5 ms to go; the card needs 1 ms.)
    slots[1] = .{ .active = true, .gen = 5, .claim = .{ .task = 1, .first = 0, .count = 1 }, .est_ns = 5e5, .start_ns = sh.sinceStart() };
    try std.testing.expectEqual(null, sh.pickBackup());
}

test "the card's time for k of a population's networks lies between its two timings" {
    const st: TaskState = .{ .card_ns = 3e3, .card1_ns = 1e3 };
    try std.testing.expectEqual(1e3, st.cardFor(1, 3));
    try std.testing.expectEqual(2e3, st.cardFor(2, 3));
    try std.testing.expectEqual(3e3, st.cardFor(3, 3));
    // Untimed alone: the population's time stands in.
    try std.testing.expectEqual(3e3, (TaskState{ .card_ns = 3e3 }).cardFor(1, 3));
    // A lone seed of a 3-seed task, 0.75 s to go by progress: the card's
    // population time (1 s) says no, its one-network time (0.4 s) says race.
    var tasks = [_]Task{.{ .recipe = .{ .steps = 1000 }, .loss = .mse, .raw = &.{}, .y = &.{}, .n_in = 1, .n_out = 1, .rows = 1, .seeds = 3 }};
    var state = [_]TaskState{.{ .cpu_ns = 1e4, .card_ns = 1e6, .card1_ns = 4e5 }};
    var slots: [1]Slot = .{.{ .active = true, .gen = 1, .claim = .{ .task = 0, .first = 2, .count = 1 }, .est_ns = 1e7 }};
    slots[0].progress.store(400, .monotonic);
    const Noop = struct {
        fn done(_: *anyopaque, _: usize, _: usize, _: *const recipe.Trained, _: bool) void {}
    };
    var dummy: u8 = 0;
    var sh: Shared = .{ .gpa = std.testing.allocator, .io = std.testing.io, .tasks = &tasks, .state = &state, .card_list = &.{}, .cpu_list = &.{}, .ctx = &dummy, .done = Noop.done, .dev = null, .groups = true, .slots = &slots, .backup_gain = 1 };
    sh.start = std.Io.Clock.awake.now(std.testing.io);
    sh.start = .{ .nanoseconds = sh.start.nanoseconds - 500_000_000 };
    try std.testing.expectEqual(1, sh.pickBackup().?.n);
}

test "backups: seeds of one task are raced as one population, each decided alone; progress beats the estimate" {
    const io = std.testing.io;
    // One task of 4 seeds; seeds 0, 1, 2 on three CPU threads.
    var tasks = [_]Task{.{ .recipe = .{ .steps = 1000 }, .loss = .mse, .raw = &.{}, .y = &.{}, .n_in = 1, .n_out = 1, .rows = 1, .seeds = 4 }};
    // The card: 0.5 s for its population.
    var state = [_]TaskState{.{ .cpu_ns = 1e4, .card_ns = 5e5 }};
    var slots: [4]Slot = @splat(.{});
    const Noop = struct {
        fn done(_: *anyopaque, _: usize, _: usize, _: *const recipe.Trained, _: bool) void {}
    };
    var dummy: u8 = 0;
    var sh: Shared = .{ .gpa = std.testing.allocator, .io = io, .tasks = &tasks, .state = &state, .card_list = &.{}, .cpu_list = &.{}, .ctx = &dummy, .done = Noop.done, .dev = null, .groups = true, .slots = &slots, .backup_gain = 1 };
    sh.start = std.Io.Clock.awake.now(io);
    // Started 1 s ago; the estimates say nearly done (10 ms), but progress
    // says half done: 1 s to go each, more than the card's 0.5 s.
    sh.start = .{ .nanoseconds = sh.start.nanoseconds - 1_000_000_000 };
    for (slots[0..3], 0..) |*s, w| {
        // Seeds out of order across workers: 2, 0, 1.
        s.* = .{ .active = true, .gen = 3, .claim = .{ .task = 0, .first = (w + 2) % 3, .count = 1 }, .est_ns = 1e7 };
        s.progress.store(500, .monotonic);
    }
    var r = sh.pickBackup().?;
    try std.testing.expectEqual(3, r.n);
    try std.testing.expectEqual(0, r.first);
    // Member p is the slot running seed p.
    for (0..3) |p| try std.testing.expectEqual(p, slots[r.slots[p]].claim.first);
    // Seed 1's CPU copy finishes first: the card goes on for the others.
    const w1 = r.slots[1];
    try std.testing.expect(sh.winCpu(.{ .claim = slots[w1].claim, .slot = w1, .gen = 3 }));
    try std.testing.expect(!sh.card_cancel.load(.monotonic));
    // The card finishes: seeds 0 and 2 are its, seed 1 is not.
    try std.testing.expect(sh.winCard(&r, 0));
    try std.testing.expect(!sh.winCard(&r, 1));
    try std.testing.expect(sh.winCard(&r, 2));
    sh.endRace();
    // Again, but every CPU copy finishes first: then the card is canceled.
    for (slots[0..3]) |*s| {
        s.gen += 1;
        s.finished = false;
        s.backed_up = false;
    }
    r = sh.pickBackup().?;
    for (0..3) |p| {
        try std.testing.expect(!sh.card_cancel.load(.monotonic));
        const w = r.slots[p];
        try std.testing.expect(sh.winCpu(.{ .claim = slots[w].claim, .slot = w, .gen = slots[w].gen }));
    }
    try std.testing.expect(sh.card_cancel.load(.monotonic));
    sh.endRace();
    // Nearly done by progress (999 of 1000 steps): not worth racing.
    for (slots[0..3]) |*s| {
        s.gen += 1;
        s.finished = false;
        s.backed_up = false;
        s.progress.store(999, .monotonic);
    }
    try std.testing.expectEqual(null, sh.pickBackup());
}

fn check(a: Allocator, tasks: []const Task, out: anytype, st: Stats, dev: ?*vulkan.Device, x: []const f32, y: []const f32, rows: usize, pc: usize) !void {
    try std.testing.expectEqual(0, st.failed);
    try std.testing.expectEqual(12, st.card_runs + st.cpu_runs);
    for (0..4) |ti| for (0..3) |si| try std.testing.expectEqual(1, out.seen[ti][si].load(.monotonic));
    // Each result is exactly the lone run on the backend it ran on.
    var on_card: usize = 0;
    for (0..4) |ti| for (0..3) |si| {
        var r = tasks[ti].recipe;
        r.seed += si;
        r.shuffle_seed = tasks[ti].recipe.seed;
        const where: recipe.Where = if (out.card[ti][si]) .{ .backend = .vk, .device = dev } else .{};
        on_card += @intFromBool(out.card[ti][si]);
        var one = try recipe.train(a, std.testing.io, r, .mse, x, y, 2, 1, rows, where);
        defer one.deinit(a);
        try std.testing.expectEqualSlices(f32, one.params, out.params[ti][si][0..one.params.len]);
        try std.testing.expectEqual(tasks[ti].recipe.ensemble * pc, one.params.len);
    };
    try std.testing.expectEqual(st.card_runs, on_card);
    // With a card, it took some (it starts claiming before the CPU workers).
    if (dev != null) try std.testing.expect(on_card > 0 and st.card_groups > 0);
    // Without a card every run is on the CPU.
    if (dev == null) try std.testing.expectEqual(0, on_card);
}

test "tasks the card cannot train (unshared blocks) all run on CPU threads, even with backups forced" {
    const a = std.testing.allocator;
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    if (dev == null) return error.SkipZigTest;
    const g: spec_mod.Grid = .{ .h = 4, .w = 4, .c = 1 };
    const rows = 40;
    var x: [rows * 16]f32 = undefined;
    var y: [rows * 16]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(8);
    for (&x) |*v| v.* = @floatFromInt(prng.random().uintLessThan(u8, 2));
    for (&y, x) |*v, u| v.* = 1 - u;
    var tasks: [3]Task = undefined;
    const Out = struct {
        seen: [3][3]std.atomic.Value(u32) = @splat(@splat(.init(0))),
        card: [3][3]bool = @splat(@splat(false)),
        fn done(ptr: *anyopaque, ti: usize, si: usize, _: *const recipe.Trained, on_card: bool) void {
            const o: *@This() = @ptrCast(@alignCast(ptr));
            o.card[ti][si] = on_card;
            _ = o.seen[ti][si].fetchAdd(1, .monotonic);
        }
    };
    // Mixed (task 1 unshared), then every task unshared: then whatever the
    // card steals or races is a task it cannot train.
    for ([_]bool{ false, true }) |all_local| for ([_]bool{ true, false }) |card_plan| {
        for (&tasks, 0..) |*t, i| {
            const r: recipe.Recipe = .{ .layers = &.{}, .blocks = &.{4}, .grid = g, .block_shared = !all_local and i != 1, .steps = 200, .batch = 8, .check_every = 50, .seed = 3 * i };
            t.* = .{ .recipe = r, .loss = .mse, .raw = &x, .y = &y, .n_in = 16, .n_out = 16, .rows = rows, .seeds = 3 };
        }
        var out: Out = .{};
        const st = try run(a, std.testing.io, &tasks, &out, Out.done, .{ .threads = 1, .device = dev, .backup_gain = std.math.inf(f64), .card_plan = card_plan });
        try std.testing.expectEqual(0, st.failed);
        for (0..3) |ti| for (0..3) |si| {
            try std.testing.expectEqual(1, out.seen[ti][si].load(.monotonic));
            if (all_local or ti == 1) try std.testing.expect(!out.card[ti][si]);
        };
    };
}

test "pinned tasks train only where they are pinned, even with stealing and backups forced" {
    const a = std.testing.allocator;
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    if (dev == null) return error.SkipZigTest;
    const rows = 40;
    var x: [rows * 3]f32 = undefined;
    var y: [rows]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(9);
    for (&x) |*v| v.* = prng.random().float(f32);
    for (&y, 0..) |*v, i| v.* = x[i * 3] - x[i * 3 + 1];
    const Out = struct {
        seen: [4][3]std.atomic.Value(u32) = @splat(@splat(.init(0))),
        card: [4][3]bool = @splat(@splat(false)),
        fn done(ptr: *anyopaque, ti: usize, si: usize, _: *const recipe.Trained, on_card: bool) void {
            const o: *@This() = @ptrCast(@alignCast(ptr));
            o.card[ti][si] = on_card;
            _ = o.seen[ti][si].fetchAdd(1, .monotonic);
        }
    };
    const pins = [4]Pin{ .card, .cpu, .card, .cpu };
    var tasks: [4]Task = undefined;
    for (&tasks, pins, 0..) |*t, pin, i| {
        // CPU-pinned tasks long, on one thread: the idle card would race
        // them, and would take their unstarted seeds, if pins were ignored.
        const r: recipe.Recipe = .{ .layers = &.{8}, .steps = if (pin == .cpu) 3000 else 200, .batch = 8, .check_every = 50, .seed = 5 * i };
        t.* = .{ .recipe = r, .loss = .mse, .raw = &x, .y = &y, .n_in = 3, .n_out = 1, .rows = rows, .seeds = 3, .on = pin };
    }
    for ([_]bool{ true, false }) |card_plan| {
        var out: Out = .{};
        const st = try run(a, std.testing.io, &tasks, &out, Out.done, .{ .threads = 1, .device = dev, .backup_gain = std.math.inf(f64), .card_plan = card_plan });
        try std.testing.expectEqual(0, st.failed);
        for (0..4) |ti| for (0..3) |si| {
            try std.testing.expectEqual(1, out.seen[ti][si].load(.monotonic));
            try std.testing.expectEqual(pins[ti] == .card, out.card[ti][si]);
        };
    }
    // Pinned to a card that cannot train it (unshared blocks): refused.
    const g: spec_mod.Grid = .{ .h = 1, .w = 3, .c = 1 };
    var y3: [rows * 3]f32 = undefined;
    @memcpy(&y3, &x);
    var local = [1]Task{.{ .recipe = .{ .layers = &.{}, .blocks = &.{2}, .grid = g, .block_shared = false, .steps = 100, .batch = 8, .check_every = 50 }, .loss = .mse, .raw = &x, .y = &y3, .n_in = 3, .n_out = 3, .rows = rows, .seeds = 1, .on = .card }};
    var out: Out = .{};
    try std.testing.expectError(error.CannotPinToCard, run(a, std.testing.io, &local, &out, Out.done, .{ .threads = 1, .device = dev }));
}
