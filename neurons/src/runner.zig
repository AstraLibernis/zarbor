// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Many training runs at once on every CPU thread and the card, placed by
//! measurement and balanced as they go.
//!
//! A task is one setting trained from several seeds. Before anything
//! runs, a short trial times one step of each task's network on the card
//! (all its seeds as one population: one big step, docs/PLAN.md "What
//! fills the card") and on one CPU thread. `plan` then hands out tasks
//! longest first, each to the side that would finish it sooner. While
//! running, each side works down its own list and, when it runs out,
//! takes unstarted work from the far end of the other's, so neither side
//! idles while work is left (early stopping makes the plan's times only
//! estimates).
//!
//! Seed p of a task trains from seed `recipe.seed + p` with the data
//! shuffled by `recipe.seed`, whether alone or inside a population
//! (`Recipe.runs`, `shuffle_seed`; fit `independent` tests this exactly),
//! so where a run lands changes how fast it goes, not what it learns
//! (beyond the card's rounding against the CPU's).

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const recipe = @import("recipe.zig");
const cpu = @import("cpu.zig");
const vulkan = @import("vulkan.zig");
const trainer = @import("trainer.zig");
const placement = @import("placement.zig");

pub const Task = struct {
    /// Its `seed` is the base seed; `runs` and `shuffle_seed` are set by
    /// the runner.
    recipe: recipe.Recipe,
    loss: spec_mod.Loss,
    raw: []const f32,
    y: []const f32,
    n_in: u32,
    n_out: u32,
    rows: usize,
    seeds: usize,
};

/// Called once per finished seed, from a worker thread (results from
/// different calls may arrive at once: write each to its own slot). The
/// network is valid only during the call.
pub const Done = *const fn (ctx: *anyopaque, task: usize, seed: usize, tr: *const recipe.Trained, on_card: bool) void;

pub const Options = struct {
    /// CPU workers (null: every thread but one, and one more for the card).
    threads: ?u32 = null,
    /// The card (borrowed); null: CPU only.
    device: ?*vulkan.Device = null,
    /// Group a task's seeds as one population on the card. Off: every run
    /// alone, the card as one more worker (the comparison).
    groups: bool = true,
    /// Timing per backend in a trial (after warm-up).
    trial_ns: f64 = 20e6,
    /// The speed of one CPU thread while every thread is busy, as a share
    /// of its speed alone. Measured on the 9800X3D (8 cores, 16 threads;
    /// `blockspeed fill`): 0.57 for blocks, 0.42-0.63 across shapes.
    cpu_share: f64 = 0.57,
};

pub const Stats = struct {
    wall_s: f64 = 0,
    trial_s: f64 = 0,
    card_runs: usize = 0,
    card_groups: usize = 0,
    cpu_runs: usize = 0,
    failed: usize = 0,
    /// Tasks the plan gave the card (the rest went to the CPU threads).
    planned_card_tasks: usize = 0,
    /// When each side ran out of work (s from the start): the first and
    /// the last CPU worker, and the card. A gap is time a side sat idle
    /// while the other finished.
    cpu_first_idle_s: f64 = 0,
    cpu_last_idle_s: f64 = 0,
    card_idle_s: f64 = 0,
};

const TaskState = struct {
    /// Seeds handed out so far, from the front.
    next: usize = 0,
    /// One CPU thread's ns per step of one network, and the card's per
    /// step of what it trains at once (the population, or one network
    /// without groups; NaN: no card).
    cpu_ns: f64 = 0,
    card_ns: f64 = std.math.nan(f64),
};

const Claim = struct { task: usize, first: usize, count: usize };

/// Who runs what, decided before the start: tasks longest first (by one
/// seed's time on a CPU thread), each to the side that would finish it
/// sooner given what that side already has: the card training all its
/// seeds as one population, or the seeds spread over the earliest-free CPU
/// threads at their shared speed. (Sorting by the card's advantage alone
/// let one 390 s CPU run decide a 388 s sweep while the card sat idle
/// from 126 s: the longest run sets the finish, not the throughput.)
fn plan(gpa: Allocator, tasks: []const Task, state: []const TaskState, threads: usize, groups: bool, cpu_share: f64, card_list: *std.ArrayList(usize), cpu_list: *std.ArrayList(usize)) !void {
    const by_length = try gpa.alloc(usize, tasks.len);
    defer gpa.free(by_length);
    for (by_length, 0..) |*o, i| o.* = i;
    const Len = struct {
        tasks: []const Task,
        state: []const TaskState,
        fn longer(c: @This(), a: usize, b: usize) bool {
            return c.state[a].cpu_ns * @as(f64, @floatFromInt(c.tasks[a].recipe.steps)) > c.state[b].cpu_ns * @as(f64, @floatFromInt(c.tasks[b].recipe.steps));
        }
    };
    std.mem.sort(usize, by_length, Len{ .tasks = tasks, .state = state }, Len.longer);
    const free = try gpa.alloc(f64, threads);
    defer gpa.free(free);
    @memset(free, 0);
    const trial_free = try gpa.alloc(f64, threads);
    defer gpa.free(trial_free);
    var card_free: f64 = 0;
    for (by_length) |ti| {
        const st = state[ti];
        const steps: f64 = @floatFromInt(tasks[ti].recipe.steps);
        const seeds: f64 = @floatFromInt(tasks[ti].seeds);
        // CPU: each seed on the earliest-free thread.
        @memcpy(trial_free, free);
        const one = st.cpu_ns * steps / cpu_share;
        var cpu_end: f64 = 0;
        for (0..tasks[ti].seeds) |_| {
            const k = std.mem.findMin(f64, trial_free);
            trial_free[k] += one;
            cpu_end = @max(cpu_end, trial_free[k]);
        }
        const card_time = st.card_ns * steps * (if (groups) 1 else seeds);
        const card_end = if (std.math.isNan(card_time)) std.math.inf(f64) else card_free + card_time;
        if (card_end < cpu_end) {
            card_free = card_end;
            try card_list.append(gpa, ti);
        } else {
            @memcpy(free, trial_free);
            try cpu_list.append(gpa, ti);
        }
    }
}

const Shared = struct {
    gpa: Allocator,
    io: std.Io,
    tasks: []const Task,
    state: []TaskState,
    /// The plan: each side's tasks in the order it takes them.
    card_list: []const usize,
    cpu_list: []const usize,
    mutex: std.Io.Mutex = .init,
    ctx: *anyopaque,
    done: Done,
    dev: ?*vulkan.Device,
    groups: bool,
    card_runs: std.atomic.Value(usize) = .init(0),
    card_groups: std.atomic.Value(usize) = .init(0),
    cpu_runs: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(usize) = .init(0),
    /// When the workers started, and when each side ran out of work (ns).
    start: std.Io.Timestamp = undefined,
    cpu_first_idle: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),
    cpu_last_idle: std.atomic.Value(u64) = .init(0),
    card_idle: std.atomic.Value(u64) = .init(0),

    fn sinceStart(sh: *Shared) u64 {
        return @intCast(@max(0, sh.start.durationTo(std.Io.Clock.awake.now(sh.io)).nanoseconds));
    }

    fn left(sh: *const Shared, ti: usize) usize {
        return sh.tasks[ti].seeds - sh.state[ti].next;
    }

    fn take(sh: *Shared, ti: usize, n: usize) Claim {
        const st = &sh.state[ti];
        const c: Claim = .{ .task = ti, .first = st.next, .count = n };
        st.next += n;
        return c;
    }

    /// The card: every seed left of its next planned task (one seed when
    /// not grouping). Out of its own work, it takes what the CPU side has
    /// not started, from the end of the CPU list (the shortest tasks), so
    /// the card never idles while work is left.
    fn claimCard(sh: *Shared) ?Claim {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        for (sh.card_list) |ti| if (sh.left(ti) > 0) return sh.take(ti, if (sh.groups) sh.left(ti) else 1);
        var i = sh.cpu_list.len;
        while (i > 0) {
            i -= 1;
            const ti = sh.cpu_list[i];
            if (sh.left(ti) > 0) return sh.take(ti, if (sh.groups) sh.left(ti) else 1);
        }
        return null;
    }

    /// A CPU worker: one seed of its next planned task. Out of its own
    /// work, one seed of the card's last unstarted task, but only while the
    /// card has another unstarted task to go on with (a task the card is
    /// about to take would finish sooner there).
    fn claimCpu(sh: *Shared) ?Claim {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        for (sh.cpu_list) |ti| if (sh.left(ti) > 0) return sh.take(ti, 1);
        var unstarted: usize = 0;
        for (sh.card_list) |ti| unstarted += @intFromBool(sh.state[ti].next == 0);
        if (unstarted < 2) return null;
        var i = sh.card_list.len;
        while (i > 0) {
            i -= 1;
            const ti = sh.card_list[i];
            if (sh.left(ti) > 0) return sh.take(ti, 1);
        }
        return null;
    }

    fn runClaim(sh: *Shared, c: Claim, where: recipe.Where) !void {
        const task = sh.tasks[c.task];
        var r = task.recipe;
        r.runs = c.count;
        r.seed = task.recipe.seed + c.first;
        r.shuffle_seed = task.recipe.seed;
        var tr = try recipe.train(sh.gpa, sh.io, r, task.loss, task.raw, task.y, task.n_in, task.n_out, task.rows, where);
        defer tr.deinit(sh.gpa);
        if (c.count == 1) {
            sh.done(sh.ctx, c.task, c.first, &tr, where.backend == .vk);
        } else for (0..c.count) |p| {
            const m = tr.member(p);
            sh.done(sh.ctx, c.task, c.first + p, &m, where.backend == .vk);
        }
    }

    fn cpuWork(ptr: *anyopaque, _: usize, _: usize, _: usize) void {
        const sh: *Shared = @ptrCast(@alignCast(ptr));
        while (sh.claimCpu()) |c| {
            sh.runClaim(c, .{}) catch |err| {
                std.log.err("task {d} seed {d} (CPU): {t}", .{ c.task, c.first, err });
                _ = sh.failed.fetchAdd(1, .monotonic);
                continue;
            };
            _ = sh.cpu_runs.fetchAdd(1, .monotonic);
        }
        const now = sh.sinceStart();
        _ = sh.cpu_first_idle.fetchMin(now, .monotonic);
        _ = sh.cpu_last_idle.fetchMax(now, .monotonic);
    }

    fn cardWork(sh: *Shared) void {
        while (sh.claimCard()) |c| {
            sh.runClaim(c, .{ .backend = .vk, .device = sh.dev }) catch |err| {
                std.log.err("task {d} seeds {d}+{d} (card): {t}", .{ c.task, c.first, c.count, err });
                _ = sh.failed.fetchAdd(c.count, .monotonic);
                continue;
            };
            _ = sh.card_runs.fetchAdd(c.count, .monotonic);
            _ = sh.card_groups.fetchAdd(1, .monotonic);
        }
        sh.card_idle.store(sh.sinceStart(), .monotonic);
    }
};

/// Trains every seed of every task; `done` gets each result. Returns what
/// ran where and how long it took.
pub fn run(gpa: Allocator, io: std.Io, tasks: []const Task, ctx: *anyopaque, done: Done, opts: Options) !Stats {
    var stats: Stats = .{};
    const state = try gpa.alloc(TaskState, tasks.len);
    defer gpa.free(state);
    @memset(state, .{});

    // Trials, before any worker starts (so they time an idle machine).
    // Shapes repeat across tasks (one setting, several problems of one
    // size), so each is measured once.
    const t0 = std.Io.Clock.awake.now(io);
    var cache: std.StringHashMapUnmanaged(TaskState) = .empty;
    defer {
        var it = cache.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        cache.deinit(gpa);
    }
    for (tasks, state) |task, *st| {
        const pop = if (opts.groups) task.seeds else 1;
        const s = try recipe.specFor(gpa, task.recipe, task.loss, task.n_in, task.n_out);
        defer gpa.free(s.layers);
        const key = try placement.key(gpa, s, pop, task.recipe.batch);
        if (cache.get(key)) |hit| {
            gpa.free(key);
            st.* = hit;
            continue;
        }
        errdefer gpa.free(key);
        st.* = try trial(gpa, io, s, task, pop, opts);
        try cache.put(gpa, key, st.*);
    }
    stats.trial_s = secondsSince(io, t0);

    const cores: u32 = @intCast(std.Thread.getCpuCount() catch 2);
    const threads = opts.threads orelse @max(1, cores - 1 - @intFromBool(opts.device != null));
    var card_list: std.ArrayList(usize) = .empty;
    defer card_list.deinit(gpa);
    var cpu_list: std.ArrayList(usize) = .empty;
    defer cpu_list.deinit(gpa);
    try plan(gpa, tasks, state, threads, opts.groups, opts.cpu_share, &card_list, &cpu_list);
    stats.planned_card_tasks = card_list.items.len;

    var sh: Shared = .{ .gpa = gpa, .io = io, .tasks = tasks, .state = state, .card_list = card_list.items, .cpu_list = cpu_list.items, .ctx = ctx, .done = done, .dev = opts.device, .groups = opts.groups };
    const pool = try cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    sh.start = std.Io.Clock.awake.now(io);
    const card_thread: ?std.Thread = if (opts.device != null) try std.Thread.spawn(.{}, Shared.cardWork, .{&sh}) else null;
    pool.parallelFor(pool.workerCount(), &sh, Shared.cpuWork, 1);
    if (card_thread) |t| t.join();
    stats.wall_s = secondsSince(io, sh.start);
    stats.card_runs = sh.card_runs.load(.monotonic);
    stats.card_groups = sh.card_groups.load(.monotonic);
    stats.cpu_runs = sh.cpu_runs.load(.monotonic);
    stats.failed = sh.failed.load(.monotonic);
    stats.cpu_first_idle_s = @as(f64, @floatFromInt(sh.cpu_first_idle.load(.monotonic))) / 1e9;
    stats.cpu_last_idle_s = @as(f64, @floatFromInt(sh.cpu_last_idle.load(.monotonic))) / 1e9;
    stats.card_idle_s = @as(f64, @floatFromInt(sh.card_idle.load(.monotonic))) / 1e9;
    return stats;
}

fn secondsSince(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
}

/// One step of the task's network: one CPU thread, one network; the card,
/// `pop` networks. Data of the right shape (values do not change the time).
fn trial(gpa: Allocator, io: std.Io, s: spec_mod.Spec, task: Task, pop: usize, opts: Options) !TaskState {
    const rows = @min(task.rows, 512);
    const x = try gpa.alloc(f32, rows * s.inputs);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, rows * s.outputs());
    defer gpa.free(y);
    var prng: std.Random.DefaultPrng = .init(1);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (y) |*v| v.* = prng.random().float(f32);
    var st: TaskState = .{};
    const lr = try gpa.alloc(f32, pop);
    defer gpa.free(lr);
    @memset(lr, 1e-3);
    {
        var t: trainer.Trainer = try .init(gpa, io, s, lr[0..1], 1, .{ .backend = .cpu });
        defer t.deinit();
        try t.setData(x, y, rows);
        st.cpu_ns = try placement.perStep(io, &t, task.recipe.batch, opts.trial_ns);
    }
    if (opts.device) |dev| {
        var t: trainer.Trainer = try .init(gpa, io, s, lr, 1, .{ .backend = .vk, .device = dev });
        defer t.deinit();
        try t.setData(x, y, rows);
        st.card_ns = try placement.perStep(io, &t, task.recipe.batch, opts.trial_ns);
    }
    return st;
}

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
            @memcpy(o.params[ti][si], tr.params);
            o.card[ti][si] = on_card;
            _ = o.seen[ti][si].fetchAdd(1, .monotonic);
        }
    };
    var out: Out = undefined;
    const buf = try a.alloc(f32, 12 * pc);
    defer a.free(buf);
    for (0..4) |ti| for (0..3) |si| {
        out.params[ti][si] = buf[(ti * 3 + si) * pc ..][0..pc];
        out.seen[ti][si] = .init(0);
    };
    const dev: ?*vulkan.Device = vulkan.Device.init(a) catch null;
    defer if (dev) |d| d.deinit(a);
    const st = try run(a, std.testing.io, &tasks, &out, Out.done, .{ .threads = 3, .device = dev });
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
        var one = try recipe.train(a, std.testing.io, r, .mse, &x, &y, 2, 1, rows, where);
        defer one.deinit(a);
        try std.testing.expectEqualSlices(f32, one.params, out.params[ti][si]);
    };
    try std.testing.expectEqual(st.card_runs, on_card);
    // With a card, it took some (it starts claiming before the CPU workers).
    if (dev != null) try std.testing.expect(on_card > 0 and st.card_groups > 0);
    // Without a card every run is on the CPU.
    if (dev == null) try std.testing.expectEqual(0, on_card);
}
