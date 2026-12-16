// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Many training runs at once on every CPU thread and the card, placed by
//! measurement and balanced as they go.
//!
//! A task is one setting trained from several seeds. Before anything
//! runs, a short trial times one step of each task's network on the card
//! (one network, and all its seeds as one population: one big step,
//! plans/zarbor/archive/neurons-PLAN-2026-11-30.md "What fills the card") and on a CPU thread while every
//! thread is busy. `plan` then hands out tasks longest first, each to the
//! side that would finish it sooner. While running, each side works down
//! its own list and, when it runs out, takes unstarted work from the far
//! end of the other's. When the card has nothing left it races the CPU
//! runs with the most time left (from their progress, not the estimate),
//! a task's seeds as one population; the first copy of each seed to
//! finish is kept and the other canceled (`fit` `cancel`, `progress`).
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
const vk_trainer = @import("vk_trainer.zig");
const trainer = @import("trainer.zig");
const placement = @import("placement.zig");

pub const Task = struct {
    /// Its `seed` is the base seed; `runs` is set by the runner, and
    /// `shuffle_seed` too when the recipe leaves it null (then every seed
    /// shares the base seed's shuffle).
    recipe: recipe.Recipe,
    loss: spec_mod.Loss,
    raw: []const f32,
    y: []const f32,
    n_in: u32,
    n_out: u32,
    rows: usize,
    seeds: usize,
    /// Where its seeds train. `auto`: placed by trial, and moved by
    /// stealing and backups. `card` / `cpu`: only there, never moved, so
    /// its times compare with other runs pinned to the same side.
    on: Pin = .auto,
};

pub const Pin = enum { auto, card, cpu };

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
    /// Timing per backend in a trial (after warm-up). The plan needs the
    /// order of magnitude, not the last percent.
    trial_ns: f64 = 5e6,
    /// The card, out of work, starts a backup copy of a CPU run when its
    /// estimate for the run is below `backup_gain` x the CPU run's estimated
    /// time left; the first copy to finish is kept, the other canceled.
    /// 0: no backups.
    backup_gain: f64 = 1,
    /// False: plan every task for the CPU threads; the card only takes
    /// what they have not started and backs up what they are still on (a
    /// helper). Tests use it to make stealing and backups certain.
    card_plan: bool = true,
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
    /// Distinct network shapes timed by the trials.
    shapes: usize = 0,
    /// Backup copies the card started of CPU runs, and how many finished
    /// first (counted in card_runs).
    backups: usize = 0,
    backups_won: usize = 0,
    /// When each side ran out of work (s from the start): the first and
    /// the last CPU worker, and the card. A gap is time a side sat idle
    /// while the other finished.
    cpu_first_idle_s: f64 = 0,
    cpu_last_idle_s: f64 = 0,
    card_idle_s: f64 = 0,
    /// The card thread's time: in `fit` (the card training and scoring
    /// held-back rows), around it (encoding and copying the rows, building
    /// the trainer, reading the parameters back), and in `done` (the
    /// caller's use of each result, e.g. scoring on test rows).
    card_fit_s: f64 = 0,
    card_setup_s: f64 = 0,
    card_done_s: f64 = 0,
};

pub const TaskState = struct {
    /// Seeds handed out so far, from the front.
    next: usize = 0,
    /// One CPU thread's ns per step of one network, and the card's per
    /// step of what it trains at once (the population, or one network
    /// without groups; NaN: no card).
    cpu_ns: f64 = 0,
    card_ns: f64 = std.math.nan(f64),
    /// The card's ns per step of one of those networks (NaN: not timed;
    /// then `card_ns` stands in).
    card1_ns: f64 = std.math.nan(f64),

    /// The card's ns per step for `k` of the task's networks at once, of a
    /// population of `pop`: measured at 1 and at `pop`, straight between.
    /// (Timing k networks by the full population's time made a lone seed
    /// look 3x dearer than it is on wide nets, and the card stayed idle
    /// beside a 113 s CPU tail.)
    pub fn cardFor(st: TaskState, k: usize, pop: usize) f64 {
        if (std.math.isNan(st.card1_ns) or pop <= 1) return st.card_ns;
        const f = @as(f64, @floatFromInt(@min(k, pop) - 1)) / @as(f64, @floatFromInt(pop - 1));
        return st.card1_ns + (st.card_ns - st.card1_ns) * f;
    }
};

const Claim = struct { task: usize, first: usize, count: usize };

/// How often the idle card looks again for a CPU run worth racing.
const backup_poll_ms = 50;

/// Whether a task's seeds train as one population on the card. An
/// ensemble already is a population whose answers are averaged, so its
/// seeds go one at a time.
/// Whether the card trains this task's seeds as one population (groups on,
/// no ensemble); otherwise it trains the ensemble's networks one seed at a
/// time. `cardPopulation` is the networks per card run either way.
pub fn grouped(task: Task, groups: bool) bool {
    return groups and task.recipe.ensemble == 1;
}

pub fn cardPopulation(task: Task, groups: bool) usize {
    return if (grouped(task, groups)) task.seeds else task.recipe.ensemble;
}

/// Who runs what, decided before the start: tasks longest first (by one
/// seed's time on a CPU thread), each to the side that would finish it
/// sooner given what that side already has: the card training all its
/// seeds as one population, or the seeds spread over the earliest-free CPU
/// threads at their shared speed. (Sorting by the card's advantage alone
/// let one 390 s CPU run decide a 388 s sweep while the card sat idle
/// from 126 s: the longest run sets the finish, not the throughput.)
fn plan(gpa: Allocator, tasks: []const Task, state: []const TaskState, threads: usize, groups: bool, card_plan: bool, card_list: *std.ArrayList(usize), cpu_list: *std.ArrayList(usize)) !void {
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
        // Timed with every thread busy, so already the shared speed.
        const one = st.cpu_ns * steps;
        var cpu_end: f64 = 0;
        for (0..tasks[ti].seeds) |_| {
            const k = std.mem.findMin(f64, trial_free);
            trial_free[k] += one;
            cpu_end = @max(cpu_end, trial_free[k]);
        }
        const card_time = st.card_ns * steps * (if (grouped(tasks[ti], groups)) 1 else seeds);
        const card_end = if (std.math.isNan(card_time)) std.math.inf(f64) else card_free + card_time;
        const to_card = switch (tasks[ti].on) {
            .auto => card_plan and card_end < cpu_end,
            // No card time: no card, or one that cannot train this network.
            .card => if (std.math.isNan(card_time)) return error.CannotPinToCard else true,
            .cpu => false,
        };
        if (to_card) {
            card_free = card_end;
            try card_list.append(gpa, ti);
        } else {
            @memcpy(free, trial_free);
            try cpu_list.append(gpa, ti);
        }
    }
}

pub const Shared = struct {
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
    card_fit_ns: std.atomic.Value(u64) = .init(0),
    card_setup_ns: std.atomic.Value(u64) = .init(0),
    card_done_ns: std.atomic.Value(u64) = .init(0),
    /// One per CPU worker: the run it is on (for backups).
    slots: []Slot,
    /// Cancels the card's backup once every CPU run it races has finished
    /// first.
    card_cancel: std.atomic.Value(bool) = .init(false),
    /// The CPU runs the card is racing (under the lock).
    card_race: ?CardRace = null,
    backup_gain: f64,
    backups: std.atomic.Value(usize) = .init(0),
    backups_won: std.atomic.Value(usize) = .init(0),

    pub fn sinceStart(sh: *Shared) u64 {
        return @intCast(@max(0, sh.start.durationTo(std.Io.Clock.awake.now(sh.io)).nanoseconds));
    }

    fn left(sh: *const Shared, ti: usize) usize {
        return sh.tasks[ti].seeds - sh.state[ti].next;
    }

    /// Seeds the card takes of a task at once: all that are left, or one.
    fn cardCount(sh: *const Shared, ti: usize) usize {
        return if (grouped(sh.tasks[ti], sh.groups)) sh.left(ti) else 1;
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
        for (sh.card_list) |ti| if (sh.left(ti) > 0) return sh.take(ti, sh.cardCount(ti));
        var i = sh.cpu_list.len;
        while (i > 0) {
            i -= 1;
            const ti = sh.cpu_list[i];
            // A task the card cannot train has no card time (NaN).
            if (std.math.isNan(sh.state[ti].card_ns) or sh.tasks[ti].on == .cpu) continue;
            if (sh.left(ti) > 0) return sh.take(ti, sh.cardCount(ti));
        }
        return null;
    }

    /// A CPU worker `w`: its claim, recorded in its slot (for backups).
    fn claimCpu(sh: *Shared, w: usize) ?Copy {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        const c = sh.pickCpu() orelse return null;
        const s = &sh.slots[w];
        s.gen += 1;
        s.active = true;
        s.finished = false;
        s.backed_up = false;
        s.cancel.store(false, .monotonic);
        s.progress.store(0, .monotonic);
        s.claim = c;
        s.start_ns = sh.sinceStart();
        s.est_ns = sh.state[c.task].cpu_ns * @as(f64, @floatFromInt(sh.tasks[c.task].recipe.steps));
        return .{ .claim = c, .slot = w, .gen = s.gen };
    }

    /// Time a CPU run still needs, in ns. From its progress once it has
    /// any (steps done so far, at the speed it is really going: the trials'
    /// estimates were 2.7x short for wide nets timed on an idle machine);
    /// before that, the estimate, and a run past it is assumed to need a
    /// quarter of its time so far again.
    fn timeLeft(sh: *Shared, s: *const Slot, now: f64) f64 {
        const elapsed = now - @as(f64, @floatFromInt(s.start_ns));
        const done: f64 = @floatFromInt(s.progress.load(.monotonic));
        const total: f64 = @floatFromInt(sh.tasks[s.claim.task].recipe.steps);
        if (done > 0) return elapsed * @max(total - done, 0) / done;
        return @max(s.est_ns - elapsed, 0.25 * elapsed);
    }

    fn eligible(s: *const Slot) bool {
        return s.active and !s.finished and !s.backed_up;
    }

    /// The card, out of work: one population racing the CPU runs of one
    /// task whose seeds follow one another (seeds 4, 5, 6 of a task on
    /// three threads: the card trains them together as fast as one), the
    /// group whose slowest run has the most time left, if the card would
    /// finish sooner (by `backup_gain`).
    pub fn pickBackup(sh: *Shared) ?CardRace {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        const now: f64 = @floatFromInt(sh.sinceStart());
        var best: ?CardRace = null;
        var most: f64 = 0;
        for (sh.slots, 0..) |*s, w| {
            if (!eligible(s)) continue;
            const ti = s.claim.task;
            const task = sh.tasks[ti];
            if (task.on == .cpu) continue;
            // Start groups at their lowest seed only.
            if (grouped(task, sh.groups) and s.claim.first > 0 and sh.slotOf(ti, s.claim.first - 1) != null) continue;
            var g: CardRace = .{ .task = ti, .first = s.claim.first };
            g.add(w, s.gen);
            var slowest = sh.timeLeft(s, now);
            if (grouped(task, sh.groups)) while (g.n < max_race) {
                const nw = sh.slotOf(ti, g.first + g.n) orelse break;
                g.add(nw, sh.slots[nw].gen);
                slowest = @max(slowest, sh.timeLeft(&sh.slots[nw], now));
            };
            // The card's time for these g.n networks.
            const pop = if (grouped(task, sh.groups)) task.seeds else 1;
            const card = sh.state[ti].cardFor(g.n, pop) * @as(f64, @floatFromInt(task.recipe.steps));
            if (std.math.isNan(card) or card >= slowest * sh.backup_gain) continue;
            if (best == null or slowest > most) {
                best = g;
                most = slowest;
            }
        }
        const g = best orelse return null;
        for (g.slots[0..g.n]) |w| sh.slots[w].backed_up = true;
        var race = g;
        race.pending = g.n;
        sh.card_race = race;
        sh.card_cancel.store(false, .monotonic);
        _ = sh.backups.fetchAdd(g.n, .monotonic);
        return race;
    }

    /// The eligible slot running seed `seed` of task `ti` (lock held).
    fn slotOf(sh: *Shared, ti: usize, seed: usize) ?usize {
        for (sh.slots, 0..) |*s, w| if (eligible(s) and s.claim.task == ti and s.claim.first == seed) return w;
        return null;
    }

    /// The CPU copy finished: true if first. When the card was racing it
    /// and every run it races is now decided, the card's copy is canceled.
    pub fn winCpu(sh: *Shared, copy: Copy) bool {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        const s = &sh.slots[copy.slot];
        if (s.gen != copy.gen or s.finished) return false;
        s.finished = true;
        if (sh.card_race) |*r| if (r.has(copy.slot, copy.gen)) {
            r.pending -= 1;
            if (r.pending == 0) sh.card_cancel.store(true, .monotonic);
        };
        return true;
    }

    /// Member p of the card's race finished: true if first (the CPU copy
    /// is then canceled). False if the CPU copy finished first, or the
    /// worker has moved on to another run.
    pub fn winCard(sh: *Shared, race: *const CardRace, p: usize) bool {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        const s = &sh.slots[race.slots[p]];
        if (s.gen != race.gens[p] or s.finished) return false;
        s.finished = true;
        s.cancel.store(true, .monotonic);
        return true;
    }

    pub fn endRace(sh: *Shared) void {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        sh.card_race = null;
    }

    /// Whether any CPU worker is still on a run.
    pub fn cpuBusy(sh: *Shared) bool {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        for (sh.slots) |s| if (s.active and !s.finished) return true;
        return false;
    }

    fn release(sh: *Shared, w: usize) void {
        sh.mutex.lockUncancelable(sh.io);
        defer sh.mutex.unlock(sh.io);
        sh.slots[w].active = false;
    }

    /// One seed of the CPU worker's next planned task. Out of its own
    /// work, one seed of the card's last unstarted task, but only while the
    /// card has another unstarted task to go on with (a task the card is
    /// about to take would finish sooner there). Call with the lock held.
    fn pickCpu(sh: *Shared) ?Claim {
        for (sh.cpu_list) |ti| if (sh.left(ti) > 0) return sh.take(ti, 1);
        var unstarted: usize = 0;
        for (sh.card_list) |ti| unstarted += @intFromBool(sh.state[ti].next == 0);
        if (unstarted < 2) return null;
        var i = sh.card_list.len;
        while (i > 0) {
            i -= 1;
            const ti = sh.card_list[i];
            if (sh.tasks[ti].on == .card) continue;
            if (sh.left(ti) > 0) return sh.take(ti, 1);
        }
        return null;
    }

    /// Trains a claim and hands each seed's result to `done`, except seeds
    /// of a race whose other copy finished first. Returns the seeds handed
    /// on.
    fn runClaim(sh: *Shared, c: Claim, where: recipe.Where, race: Racing) !usize {
        const task = sh.tasks[c.task];
        var r = task.recipe;
        r.runs = c.count;
        r.seed = task.recipe.seed + c.first;
        r.shuffle_seed = task.recipe.shuffle_seed orelse task.recipe.seed;
        const on_card = where.backend == .vk;
        const t0 = std.Io.Clock.awake.now(sh.io);
        var tr = try recipe.train(sh.gpa, sh.io, r, task.loss, task.raw, task.y, task.n_in, task.n_out, task.rows, where);
        defer tr.deinit(sh.gpa);
        const t1 = std.Io.Clock.awake.now(sh.io);
        var handed: usize = 0;
        for (0..c.count) |p| {
            const first = switch (race) {
                .alone => true,
                .cpu => |copy| sh.winCpu(copy),
                .card => |cr| sh.winCard(cr, p),
            };
            if (!first) continue;
            handed += 1;
            if (c.count == 1) {
                sh.done(sh.ctx, c.task, c.first, &tr, on_card);
            } else {
                const m = tr.member(p);
                sh.done(sh.ctx, c.task, c.first + p, &m, on_card);
            }
        }
        if (on_card) {
            // Where the card's thread spends its time (Stats).
            const ns = struct {
                fn f(a: std.Io.Timestamp, b: std.Io.Timestamp) u64 {
                    return @intCast(@max(0, a.durationTo(b).nanoseconds));
                }
            }.f;
            const fit_ns: u64 = @trunc(tr.secs * 1e9);
            const train_ns = ns(t0, t1);
            _ = sh.card_fit_ns.fetchAdd(fit_ns, .monotonic);
            _ = sh.card_setup_ns.fetchAdd(train_ns -| fit_ns, .monotonic);
            _ = sh.card_done_ns.fetchAdd(ns(t1, std.Io.Clock.awake.now(sh.io)), .monotonic);
        }
        return handed;
    }

    fn cpuWork(ptr: *anyopaque, w: usize, _: usize, _: usize) void {
        const sh: *Shared = @ptrCast(@alignCast(ptr));
        while (sh.claimCpu(w)) |copy| {
            defer sh.release(w);
            const c = copy.claim;
            const s = &sh.slots[w];
            const won = sh.runClaim(c, .{ .cancel = &s.cancel, .progress = &s.progress }, .{ .cpu = copy }) catch |err| {
                // Canceled: the card's backup finished first and counted it.
                if (err != error.Canceled) {
                    std.log.err("task {d} seed {d} (CPU): {t}", .{ c.task, c.first, err });
                    _ = sh.failed.fetchAdd(1, .monotonic);
                }
                continue;
            };
            _ = sh.cpu_runs.fetchAdd(won, .monotonic);
        }
        const now = sh.sinceStart();
        _ = sh.cpu_first_idle.fetchMin(now, .monotonic);
        _ = sh.cpu_last_idle.fetchMax(now, .monotonic);
    }

    fn cardWork(sh: *Shared) void {
        const where: recipe.Where = .{ .backend = .vk, .device = sh.dev };
        while (sh.claimCard()) |c| {
            _ = sh.runClaim(c, where, .alone) catch |err| {
                std.log.err("task {d} seeds {d}+{d} (card): {t}", .{ c.task, c.first, c.count, err });
                _ = sh.failed.fetchAdd(c.count, .monotonic);
                continue;
            };
            _ = sh.card_runs.fetchAdd(c.count, .monotonic);
            _ = sh.card_groups.fetchAdd(1, .monotonic);
        }
        sh.card_idle.store(sh.sinceStart(), .monotonic);
        // Out of work: race the CPU runs with the most time left. While
        // CPU runs go on, keep looking: a run not worth racing now (its
        // estimate said it was nearly done) can be later, when it is
        // overdue. (Looking once and leaving let three 47 s CPU runs finish
        // alone while the card sat idle from 19 s; the card does one in 5.)
        var backup = where;
        backup.cancel = &sh.card_cancel;
        while (true) {
            const race = sh.pickBackup() orelse {
                if (!sh.cpuBusy()) break;
                std.Io.sleep(sh.io, .fromMilliseconds(backup_poll_ms), .awake) catch break;
                continue;
            };
            defer sh.endRace();
            const c: Claim = .{ .task = race.task, .first = race.first, .count = race.n };
            const won = sh.runClaim(c, backup, .{ .card = &race }) catch |err| {
                // Canceled: every CPU copy finished first. A real failure
                // leaves the CPU copies to finish their runs.
                if (err != error.Canceled) std.log.err("backup of task {d} seeds {d}+{d} (card): {t}", .{ c.task, c.first, c.count, err });
                continue;
            };
            _ = sh.card_runs.fetchAdd(won, .monotonic);
            _ = sh.backups_won.fetchAdd(won, .monotonic);
        }
    }
};

/// A CPU worker's current run, for backups.
pub const Slot = struct {
    active: bool = false,
    /// Counts the worker's runs, so a backup of an earlier one cannot
    /// claim a later one.
    gen: u64 = 0,
    claim: Claim = .{ .task = 0, .first = 0, .count = 0 },
    start_ns: u64 = 0,
    est_ns: f64 = 0,
    finished: bool = false,
    backed_up: bool = false,
    cancel: std.atomic.Value(bool) = .init(false),
    /// Steps done (fit `progress`).
    progress: std.atomic.Value(u64) = .init(0),
};

/// One CPU run (a worker's slot, at one generation).
const Copy = struct { claim: Claim, slot: usize, gen: u64 };

/// What a run races: nothing, the card (a CPU copy), or CPU runs (the
/// card's population, member p racing the CPU run of seed first + p).
const Racing = union(enum) {
    alone,
    cpu: Copy,
    card: *const CardRace,
};

/// Most CPU runs the card races at once.
const max_race = 16;

/// The card's backup population: CPU runs of one task with seeds first,
/// first + 1, ...
const CardRace = struct {
    task: usize,
    first: usize,
    n: usize = 0,
    slots: [max_race]usize = undefined,
    gens: [max_race]u64 = undefined,
    /// Members whose race is not yet decided by a CPU copy finishing.
    pending: usize = 0,

    fn add(r: *CardRace, slot: usize, gen: u64) void {
        r.slots[r.n] = slot;
        r.gens[r.n] = gen;
        r.n += 1;
    }

    fn has(r: *const CardRace, slot: usize, gen: u64) bool {
        for (r.slots[0..r.n], r.gens[0..r.n]) |s, g| if (s == slot and g == gen) return true;
        return false;
    }
};

/// One task's measured speed, as the runner plans with it: a CPU thread's
/// ns per step of one network with every thread busy, and the card's ns
/// per step of what it trains at once (NaN: no card, or one it cannot
/// train), and of one network of it (NaN: not timed).
pub const Timing = struct { cpu_ns: f64, card_ns: f64, card1_ns: f64 };

/// Times every task's shape as `run` does before it plans (each shape once,
/// the CPU trials on every thread at once, the card's beside them), and
/// trains nothing. For learning and checking a cost model.
pub fn timeShapes(gpa: Allocator, io: std.Io, tasks: []const Task, opts: Options, out: []Timing) !void {
    std.debug.assert(out.len == tasks.len);
    const state = try gpa.alloc(TaskState, tasks.len);
    defer gpa.free(state);
    @memset(state, .{});
    const cores: u32 = @intCast(std.Thread.getCpuCount() catch 2);
    const threads = opts.threads orelse @max(1, cores -| (1 + @as(u32, @intFromBool(opts.device != null))));
    _ = try trials(gpa, io, tasks, opts, threads, state);
    for (state, out) |st, *o| o.* = .{ .cpu_ns = st.cpu_ns, .card_ns = st.card_ns, .card1_ns = st.card1_ns };
}

/// Trials, before any run starts: each task's speed into `state`. Shapes
/// repeat across tasks (settings that change no layer, seeds), so each is
/// measured once. Returns the number of distinct shapes.
fn trials(gpa: Allocator, io: std.Io, tasks: []const Task, opts: Options, threads: u32, state: []TaskState) !usize {
    var shapes: std.ArrayList(Shape) = .empty;
    defer {
        for (shapes.items) |*sh| sh.deinit(gpa);
        shapes.deinit(gpa);
    }
    var by_key: std.StringHashMapUnmanaged(usize) = .empty;
    defer by_key.deinit(gpa);
    const shape_of = try gpa.alloc(usize, tasks.len);
    defer gpa.free(shape_of);
    for (tasks, shape_of, 0..) |task, *so, ti| {
        // The card trains a population (an ensemble's networks, or the
        // task's seeds); a CPU thread one seed (an ensemble's networks).
        const card_pop = cardPopulation(task, opts.groups);
        const s = try recipe.specFor(gpa, task.recipe, task.loss, task.n_in, task.n_out);
        var keep = false;
        defer if (!keep) gpa.free(s.layers);
        const key = try placement.key(gpa, s, card_pop, task.recipe.batch);
        if (by_key.get(key)) |i| {
            gpa.free(key);
            so.* = i;
            continue;
        }
        errdefer gpa.free(key);
        try shapes.append(gpa, .{ .key = key, .spec = s, .task = ti, .card_pop = card_pop, .cpu_pop = task.recipe.ensemble });
        keep = true;
        try by_key.put(gpa, key, shapes.items.len - 1);
        so.* = shapes.items.len - 1;
    }
    try trialAll(gpa, io, tasks, shapes.items, threads, opts);
    for (state, shape_of) |*st, si| {
        st.cpu_ns = shapes.items[si].cpu_ns;
        st.card_ns = shapes.items[si].card_ns;
        st.card1_ns = shapes.items[si].card1_ns;
    }
    return shapes.items.len;
}

/// Trains every seed of every task; `done` gets each result. Returns what
/// ran where and how long it took.
pub fn run(gpa: Allocator, io: std.Io, tasks: []const Task, ctx: *anyopaque, done: Done, opts: Options) !Stats {
    var stats: Stats = .{};
    const state = try gpa.alloc(TaskState, tasks.len);
    defer gpa.free(state);
    @memset(state, .{});

    const cores: u32 = @intCast(std.Thread.getCpuCount() catch 2);
    const threads = opts.threads orelse @max(1, cores -| (1 + @as(u32, @intFromBool(opts.device != null))));

    const t0 = std.Io.Clock.awake.now(io);
    stats.shapes = try trials(gpa, io, tasks, opts, threads, state);
    stats.trial_s = secondsSince(io, t0);

    var card_list: std.ArrayList(usize) = .empty;
    defer card_list.deinit(gpa);
    var cpu_list: std.ArrayList(usize) = .empty;
    defer cpu_list.deinit(gpa);
    try plan(gpa, tasks, state, threads, opts.groups, opts.card_plan, &card_list, &cpu_list);
    stats.planned_card_tasks = card_list.items.len;

    const pool = try cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    const slots = try gpa.alloc(Slot, pool.workerCount());
    defer gpa.free(slots);
    @memset(slots, .{});
    var sh: Shared = .{ .gpa = gpa, .io = io, .tasks = tasks, .state = state, .card_list = card_list.items, .cpu_list = cpu_list.items, .ctx = ctx, .done = done, .dev = opts.device, .groups = opts.groups, .slots = slots, .backup_gain = opts.backup_gain };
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
    stats.card_fit_s = @as(f64, @floatFromInt(sh.card_fit_ns.load(.monotonic))) / 1e9;
    stats.card_setup_s = @as(f64, @floatFromInt(sh.card_setup_ns.load(.monotonic))) / 1e9;
    stats.card_done_s = @as(f64, @floatFromInt(sh.card_done_ns.load(.monotonic))) / 1e9;
    stats.backups = sh.backups.load(.monotonic);
    stats.backups_won = sh.backups_won.load(.monotonic);
    return stats;
}

fn secondsSince(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
}

/// One network shape to time (several tasks may share it).
const Shape = struct {
    key: []u8,
    /// Owns its layers.
    spec: spec_mod.Spec,
    /// The first task with this shape (its batch and rows).
    task: usize,
    card_pop: usize,
    cpu_pop: usize,
    cpu_ns: f64 = 0,
    card_ns: f64 = std.math.nan(f64),
    card1_ns: f64 = std.math.nan(f64),

    pub fn deinit(sh: *Shape, gpa: Allocator) void {
        gpa.free(sh.key);
        gpa.free(sh.spec.layers);
    }
};

/// Times every shape: the CPU trials on every thread at once (so each
/// measures a thread's speed while all are busy, as in the real run), the
/// card's one after another on a thread of its own at the same time
/// (warmed once: back to back, its clocks stay up).
fn trialAll(gpa: Allocator, io: std.Io, tasks: []const Task, shapes: []Shape, threads: u32, opts: Options) !void {
    const Ctx = struct {
        gpa: Allocator,
        io: std.Io,
        tasks: []const Task,
        shapes: []Shape,
        opts: Options,
        next: std.atomic.Value(usize) = .init(0),
        /// Shapes whose CPU trial has not finished.
        unfinished: std.atomic.Value(usize),
        failed: std.atomic.Value(bool) = .init(false),

        fn cpuWork(ptr: *anyopaque, w: usize, _: usize, _: usize) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (true) {
                const i = c.next.fetchAdd(1, .monotonic);
                if (i >= c.shapes.len) break;
                c.shapes[i].cpu_ns = c.time(&c.shapes[i], .{ .backend = .cpu }, c.shapes[i].cpu_pop, 0) catch blk: {
                    c.failed.store(true, .monotonic);
                    break :blk 0;
                };
                _ = c.unfinished.fetchSub(1, .monotonic);
            }
            // Keep this thread busy (timing a shape again, result unused)
            // until every trial is done, so the last trials also run with
            // every thread loaded, as the real run will. (Without it the
            // widest nets, timed last on an idling machine, were estimated
            // 2.7x short and planned late: a 40 s tail.)
            var k = w;
            while (c.unfinished.load(.monotonic) > 0) : (k += 1) {
                // A filler that fails only stops this thread's filling.
                _ = c.time(&c.shapes[k % c.shapes.len], .{ .backend = .cpu }, 1, 0) catch break;
            }
        }

        fn cardWork(c: *@This()) void {
            for (c.shapes, 0..) |*sh, i| {
                // Left at NaN: never planned, stolen or raced on the card.
                if (!vk_trainer.Trainer.supports(sh.spec)) continue;
                const warm = if (i == 0) placement.card_warm_ns else 0;
                const on_card: trainer.Options = .{ .backend = .vk, .device = c.opts.device };
                sh.card_ns = c.time(sh, on_card, sh.card_pop, warm) catch blk: {
                    c.failed.store(true, .monotonic);
                    break :blk std.math.nan(f64);
                };
                // One of the population's networks alone (for backups of a
                // few seeds). An ensemble's population is one run already.
                if (sh.card_pop > 1 and sh.cpu_pop == 1) sh.card1_ns = c.time(sh, on_card, 1, 0) catch blk: {
                    c.failed.store(true, .monotonic);
                    break :blk std.math.nan(f64);
                };
            }
        }

        /// ns per step of `pop` networks of this shape. Data of the right
        /// shape (its values do not change the time).
        fn time(c: *@This(), sh: *const Shape, opts_t: trainer.Options, pop: usize, warm: f64) !f64 {
            const a = std.heap.smp_allocator;
            const s = sh.spec;
            const task = c.tasks[sh.task];
            const rows = @min(task.rows, 512);
            const x = try a.alloc(f32, rows * s.inputs);
            defer a.free(x);
            const y = try a.alloc(f32, rows * s.outputs());
            defer a.free(y);
            var prng: std.Random.DefaultPrng = .init(1);
            for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
            for (y) |*v| v.* = prng.random().float(f32);
            const lr = try a.alloc(f32, pop);
            defer a.free(lr);
            @memset(lr, 1e-3);
            var t: trainer.Trainer = try .init(a, c.io, s, lr, 1, opts_t);
            defer t.deinit();
            try t.setData(x, y, rows);
            return placement.perStepWarm(c.io, &t, task.recipe.batch, c.opts.trial_ns, warm);
        }
    };
    var ctx: Ctx = .{ .gpa = gpa, .io = io, .tasks = tasks, .shapes = shapes, .opts = opts, .unfinished = .init(shapes.len) };
    const card_thread: ?std.Thread = if (opts.device != null) try std.Thread.spawn(.{}, Ctx.cardWork, .{&ctx}) else null;
    const pool = try cpu.Pool.init(gpa, threads);
    defer pool.deinit();
    pool.parallelFor(pool.workerCount(), &ctx, Ctx.cpuWork, 1);
    if (card_thread) |t| t.join();
    if (ctx.failed.load(.monotonic)) return error.TrialFailed;
}
