// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `gradients combo`: speed x accuracy. For each kind of data, a grid of
//! its strongest settings *combined* (one knob at a time missed that
//! sigmoid and weight decay collapse together), every setting on its
//! problems, 3 seeds, through `challenges.runMany` (every CPU thread and
//! the card). Per problem: score against seconds per run, and the Pareto
//! front (settings that no other beats on both).
//!
//! Every run appends its results to `docs/history/gradients-combo.tsv`
//! (date, commit, whether the tree had changes, problem, setting, score,
//! time), then compares itself with the previous run of each setting: a
//! score that moved beyond its seeds' spread, a time that moved by more
//! than `time_change`. Speed work should move only times; a moved score is
//! news. The trend table shows each problem's best over the runs.
//!
//! `combo dry`: 1 seed, 1/20 of the steps, no history (checks the grid and
//! measures how long the real run will take).

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;

pub const history_path = "docs/history/gradients-combo.tsv";
const history_dir = "docs/history";
const header = "date\tcommit\tdirty\tproblem\tsetting\tseeds\tscore\tscore_sd\tscore_worst\tsecs\tcard_runs\n";

/// A time change past this share is reported (placement and machine load
/// move run times by ~10%).
const time_change = 0.2;
const seeds = 3;

const Problem = struct { name: []const u8, challenge: ch.Challenge, family: Family };
const Family = enum {
    picture,
    noisy,
    smooth,
    board,
    // Exact answers, tested on every input where possible (src/checkable.zig).
    game,
    grammar,
    bits,
    sort,
    graph,

    /// Trained on the card, a setting's seeds as one population (blocks).
    fn onCard(f: Family) bool {
        return f == .board or f == .graph;
    }
};

fn board(kind: ch.Kind, level: u32) ch.Challenge {
    return .{ .kind = kind, .level = level, .test_rows = 1000 };
}

const problems = [_]Problem{
    .{ .name = "spirals 8", .challenge = .{ .kind = .spirals, .level = 8 }, .family = .picture },
    .{ .name = "maze 16", .challenge = .{ .kind = .maze, .level = 16 }, .family = .picture },
    .{ .name = "galaxy 8", .challenge = .{ .kind = .galaxy, .level = 8 }, .family = .picture },
    .{ .name = "noisy 3", .challenge = .{ .kind = .noisy, .level = 3 }, .family = .noisy },
    .{ .name = "smooth 20", .challenge = .{ .kind = .smooth, .level = 20 }, .family = .smooth },
    .{ .name = "life 16", .challenge = board(.life, 16), .family = .board },
    .{ .name = "rule star r2", .challenge = board(.rule, 3), .family = .board },
    .{ .name = "tictactoe winner", .challenge = .{ .kind = .tictactoe, .level = 0, .rows = 3000 }, .family = .game },
    .{ .name = "tictactoe move", .challenge = .{ .kind = .tictactoe, .level = 1, .rows = 3000 }, .family = .game },
    .{ .name = "brackets 16", .challenge = .{ .kind = .brackets, .level = 16, .rows = 3000 }, .family = .grammar },
    .{ .name = "parity 12", .challenge = .{ .kind = .parity, .level = 12, .rows = 3000 }, .family = .bits },
    .{ .name = "parity 16", .challenge = .{ .kind = .parity, .level = 16, .rows = 3000 }, .family = .bits },
    .{ .name = "sorting 6", .challenge = .{ .kind = .sorting, .level = 6, .rows = 20000 }, .family = .sort },
    .{ .name = "connect 8", .challenge = .{ .kind = .connect, .level = 8, .rows = 20000 }, .family = .graph },
    .{ .name = "regions 8", .challenge = .{ .kind = .connect, .level = 108, .rows = 20000 }, .family = .graph },
};

const Setting = struct { label: []const u8, recipe: Recipe };

const dense: Recipe = .{ .steps = 30_000, .batch = 64 };
const two64: []const u32 = &.{ 64, 64 };
const three128: []const u32 = &.{ 128, 128, 128 };
const four128: []const u32 = &.{ 128, 128, 128, 128 };
const one64: []const u32 = &.{64};
const two256: []const u32 = &.{ 256, 256 };
const three256: []const u32 = &.{ 256, 256, 256 };

/// The grid of one family, labels stable across runs (they key the history).
fn settingsOf(arena: std.mem.Allocator, f: Family) ![]Setting {
    var list: std.ArrayList(Setting) = .empty;
    switch (f) {
        .picture => {
            const layer_opts = [_]struct { []const u8, []const u32 }{ .{ "64x2", two64 }, .{ "128x3", three128 }, .{ "128x4", four128 } };
            for ([_]u32{ 0, 3 }) |four| for (layer_opts) |lo| for ([_]bool{ false, true }) |cos| for ([_]u8{ 20, 50 }) |pat| {
                var r = dense;
                r.fourier = four;
                r.layers = lo[1];
                if (cos) r.schedule = .{ .cosine = .{} };
                r.patience = pat;
                try list.append(arena, .{ .label = try arena.print("fourier {d}, {s}, {s}, patience {d}", .{ four, lo[0], if (cos) "cosine" else "constant", pat }), .recipe = r });
            };
        },
        .noisy => {
            const acts = [_]zn.spec.Activation{ .relu, .sigmoid, .softplus };
            for (acts) |act| for ([_]usize{ 1, 4 }) |ens| for ([_]f32{ 0, 1 }) |wd| for ([_]usize{ 1, 2 }) |depth| {
                var r = dense;
                r.act = act;
                r.ensemble = ens;
                r.optimizer.weight_decay = wd;
                r.layers = if (depth == 1) one64 else two64;
                try list.append(arena, .{ .label = try arena.print("{t}, ensemble {d}, decay {d}, depth {d}", .{ act, ens, wd, depth }), .recipe = r });
            };
        },
        .smooth => {
            for ([_]zn.spec.Activation{ .relu, .softplus }) |act| for ([_]u32{ 0, 3 }) |four| for ([_]usize{ 1, 4 }) |ens| for ([_]u8{ 20, 50 }) |pat| {
                var r = dense;
                r.act = act;
                r.fourier = four;
                r.ensemble = ens;
                r.patience = pat;
                try list.append(arena, .{ .label = try arena.print("{t}, fourier {d}, ensemble {d}, patience {d}", .{ act, four, ens, pat }), .recipe = r });
            };
        },
        .board => {
            const block_opts = [_]struct { []const u8, []const u32 }{ .{ "4,4", &.{ 4, 4 } }, .{ "8,8", &.{ 8, 8 } }, .{ "16,16", &.{ 16, 16 } } };
            // Batch at equal compute: as many boards as 4,000 steps of 16.
            for (block_opts) |bo| for ([_]usize{ 8, 16, 64 }) |b| {
                const r: Recipe = .{ .layers = &.{}, .blocks = bo[1], .batch = b, .steps = 4000 * 16 / b, .check_every = @max(1, 100 * 16 / b) };
                try list.append(arena, .{ .label = try arena.print("blocks {s}, batch {d} (equal compute)", .{ bo[0], b }), .recipe = r });
            };
        },
        .game => {
            const layer_opts = [_]struct { []const u8, []const u32 }{ .{ "64x2", two64 }, .{ "128x3", three128 }, .{ "256x3", three256 } };
            for (layer_opts) |lo| for ([_]u8{ 20, 50 }) |pat| for ([_]usize{ 1, 4 }) |ens| {
                var r = dense;
                r.layers = lo[1];
                r.patience = pat;
                r.ensemble = ens;
                try list.append(arena, .{ .label = try arena.print("{s}, patience {d}, ensemble {d}", .{ lo[0], pat, ens }), .recipe = r });
            };
        },
        .grammar => {
            const layer_opts = [_]struct { []const u8, []const u32 }{ .{ "64x2", two64 }, .{ "128x3", three128 } };
            for (layer_opts) |lo| for ([_]zn.spec.Activation{ .relu, .tanh }) |act| for ([_]u8{ 20, 50 }) |pat| {
                var r = dense;
                r.layers = lo[1];
                r.act = act;
                r.patience = pat;
                try list.append(arena, .{ .label = try arena.print("{s}, {t}, patience {d}", .{ lo[0], act, pat }), .recipe = r });
            };
        },
        .bits => {
            const layer_opts = [_]struct { []const u8, []const u32 }{ .{ "64x2", two64 }, .{ "128x3", three128 }, .{ "256x2", two256 } };
            for (layer_opts) |lo| for ([_]zn.spec.Activation{ .relu, .tanh }) |act| for ([_]f32{ 0.003, 0.01 }) |lr| {
                var r = dense;
                r.layers = lo[1];
                r.act = act;
                r.lr = lr;
                try list.append(arena, .{ .label = try arena.print("{s}, {t}, lr {d}", .{ lo[0], act, lr }), .recipe = r });
            };
        },
        .sort => {
            const layer_opts = [_]struct { []const u8, []const u32 }{ .{ "64x2", two64 }, .{ "128x3", three128 }, .{ "256x3", three256 } };
            for (layer_opts) |lo| for ([_]u8{ 20, 50 }) |pat| for ([_]usize{ 64, 256 }) |b| {
                var r = dense;
                r.layers = lo[1];
                r.patience = pat;
                r.batch = b;
                try list.append(arena, .{ .label = try arena.print("{s}, patience {d}, batch {d}", .{ lo[0], pat, b }), .recipe = r });
            };
        },
        .graph => {
            const block_opts = [_]struct { []const u8, []const u32 }{ .{ "16x2", &.{ 16, 16 } }, .{ "16x4", &.{ 16, 16, 16, 16 } }, .{ "16x6", &.{ 16, 16, 16, 16, 16, 16 } }, .{ "32x4", &.{ 32, 32, 32, 32 } } };
            const heads = [_]struct { []const u8, []const u32 }{ .{ "no dense layer", &.{} }, .{ "dense 64", one64 } };
            // Batch at equal compute: as many boards as 8,000 steps of 16.
            for (block_opts) |bo| for (heads) |hd| for ([_]usize{ 16, 64 }) |b| {
                const r: Recipe = .{ .layers = hd[1], .blocks = bo[1], .batch = b, .steps = 8000 * 16 / b, .check_every = @max(1, 100 * 16 / b) };
                try list.append(arena, .{ .label = try arena.print("blocks {s}, {s}, batch {d} (equal compute)", .{ bo[0], hd[0], b }), .recipe = r });
            };
        },
    }
    return list.items;
}

/// One setting on one problem, over its seeds.
const Row = struct {
    problem: []const u8,
    setting: []const u8,
    seeds: usize,
    score: f64,
    sd: f64,
    worst: f64,
    secs: f64,
    card: usize,
    front: bool = false,
};

const Stamp = struct { date: []const u8, commit: []const u8, dirty: bool };

pub fn run(init: std.process.Init, out: *std.Io.Writer, dry: bool) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    const n_seeds: usize = if (dry) 1 else seeds;

    // Jobs: every setting of a problem's family on that problem.
    var jobs: std.ArrayList(ch.Job) = .empty;
    var labels: std.ArrayList([]const u8) = .empty;
    var job_problem: std.ArrayList(usize) = .empty;
    const sets = try arena.alloc(ch.Set, problems.len);
    for (problems, sets, 0..) |p, *s, pi| {
        s.* = try ch.make(arena, p.challenge);
        for (try settingsOf(arena, p.family)) |st| {
            var r = st.recipe;
            r.seed = 100;
            if (dry) {
                r.steps = @max(r.steps / 20, 1);
                r.check_every = @max(r.check_every / 20, 1);
            }
            try jobs.append(arena, .{ .recipe = r, .set = s });
            try labels.append(arena, st.label);
            try job_problem.append(arena, pi);
        }
    }
    const outcomes = try arena.alloc(ch.Outcome, jobs.items.len * n_seeds);
    @memset(outcomes, .{});
    const dev: ?*zn.vulkan.Device = zn.vulkan.Device.init(gpa) catch null;
    defer if (dev) |d| d.deinit(gpa);

    // One device per problem, so times compare across settings and runs
    // (the runner balances load, and one setting landed on a CPU thread at
    // 4.0 s and on the card at 0.21 s): dense problems on the CPU threads
    // (where small walls belong), boards on the card, a setting's seeds as
    // one population (each seed bit-identical to a lone run).
    var cpu_jobs: std.ArrayList(ch.Job) = .empty;
    var cpu_of: std.ArrayList(usize) = .empty;
    var card_of: std.ArrayList(usize) = .empty;
    for (jobs.items, job_problem.items, 0..) |j, pi, ji| {
        if (problems[pi].family.onCard() and dev != null) try card_of.append(arena, ji) else {
            try cpu_jobs.append(arena, j);
            try cpu_of.append(arena, ji);
        }
    }
    // The card's jobs on a thread of their own while the CPU threads run
    // theirs (they share nothing but `outcomes`, at different rows).
    const Card = struct {
        gpa: std.mem.Allocator,
        io: std.Io,
        dev: ?*zn.vulkan.Device,
        jobs: []const ch.Job,
        which: []const usize,
        n_seeds: usize,
        outcomes: []ch.Outcome,
        secs: f64 = 0,
        failed: ?anyerror = null,

        fn work(c: *@This()) void {
            const t0 = std.Io.Clock.awake.now(c.io);
            for (c.which) |ji| c.one(ji) catch |err| {
                c.failed = err;
                return;
            };
            c.secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(c.io)).nanoseconds)) / 1e9;
        }
        fn one(c: *@This(), ji: usize) !void {
            const j = c.jobs[ji];
            var r = j.recipe;
            r.runs = c.n_seeds;
            var tr = try j.set.train(c.gpa, c.io, r, .{ .backend = .vk, .device = c.dev });
            defer tr.deinit(c.gpa);
            for (0..c.n_seeds) |s| {
                const m = tr.member(s);
                const o = &c.outcomes[ji * c.n_seeds + s];
                o.* = .{ .secs = tr.secs, .best_step = m.report.best_step, .on_card = true };
                o.score = try ch.score(c.gpa, j.set, &m);
                o.ok = true;
            }
        }
    };
    var card_pass: Card = .{ .gpa = gpa, .io = io, .dev = dev, .jobs = jobs.items, .which = card_of.items, .n_seeds = n_seeds, .outcomes = outcomes };
    const card_thread = try std.Thread.spawn(.{}, Card.work, .{&card_pass});
    const cpu_out = try arena.alloc(ch.Outcome, cpu_jobs.items.len * n_seeds);
    // Join the card's thread before any error returns (it writes outcomes).
    const cpu_result = ch.runMany(gpa, io, cpu_jobs.items, n_seeds, cpu_out, .{ .device = null });
    card_thread.join();
    const stats = try cpu_result;
    if (card_pass.failed) |err| return err;
    const card_s = card_pass.secs;
    for (cpu_of.items, 0..) |ji, k| @memcpy(outcomes[ji * n_seeds ..][0..n_seeds], cpu_out[k * n_seeds ..][0..n_seeds]);

    const rows = try arena.alloc(Row, jobs.items.len);
    for (rows, 0..) |*row, j| {
        const p = problems[job_problem.items[j]];
        const os = outcomes[j * n_seeds ..][0..n_seeds];
        var sum: f64 = 0;
        var worst: f64 = std.math.inf(f64);
        var secs: f64 = 0;
        var card: usize = 0;
        var ok: usize = 0;
        for (os) |o| {
            if (!o.ok) continue;
            ok += 1;
            const v = scoreOf(p.challenge.kind, o.score);
            sum += v;
            worst = @min(worst, v);
            secs += o.secs;
            card += @intFromBool(o.on_card);
        }
        const nf: f64 = @floatFromInt(@max(ok, 1));
        const mean = sum / nf;
        var vari: f64 = 0;
        for (os) |o| if (o.ok) {
            const d = scoreOf(p.challenge.kind, o.score) - mean;
            vari += d * d;
        };
        row.* = .{
            .problem = p.name,
            .setting = labels.items[j],
            .seeds = ok,
            .score = if (ok == 0) std.math.nan(f64) else mean,
            .sd = if (ok > 1) @sqrt(vari / (nf - 1)) else 0,
            .worst = if (ok == 0) std.math.nan(f64) else worst,
            .secs = secs / nf,
            .card = card,
        };
    }
    markFronts(rows);

    try out.print("# Speed x accuracy: settings combined (gradients combo{s})\n\nScore: higher is better everywhere (share right; maze: pixel centres right; galaxy, noisy, smooth: share of the variance explained; boards: cells right). Time: seconds per run, mean of {d} seed(s), on one device per problem so settings and runs compare: dense problems on CPU threads all busy at once (the runner, CPU only), boards on the card (a setting's seeds as one population, so a run's time is the population's). Front: no other setting is both at least as good and at least as fast.\n", .{ if (dry) " dry" else "", n_seeds });
    for (problems) |p| {
        try out.print("\n## {s}\n\n| | setting | score | worst seed | s per run | card |\n| --- | --- | ---: | ---: | ---: | ---: |\n", .{p.name});
        // Front first, by time; then the rest by score.
        const mine = try collect(arena, rows, p.name);
        std.mem.sort(Row, mine, {}, frontThenTime);
        for (mine) |r| {
            try out.print("| {s} | {s} | {d:.4} | {d:.4} | {d:.2} | {d}/{d} |\n", .{ if (r.front) "front" else "", r.setting, r.score, r.worst, r.secs, r.card, r.seeds });
        }
    }
    try out.print("\n{d} runs: boards on the card {d:.1} s, the rest on CPU threads {d:.1} s wall plus {d:.1} s of trials\n", .{ outcomes.len, card_s, stats.wall_s, stats.trial_s });
    if (dry) {
        try out.print("Dry run: 1 seed at 1/20 of the steps; nothing saved. The real run trains {d}x the steps on {d} seeds.\n", .{ 20, seeds });
        return out.flush();
    }

    const stamp = try stampNow(arena, io);
    const old = try readHistory(arena, io);
    try appendHistory(io, old.text, stamp, rows);
    try out.print("\nSaved {d} rows to {s} ({s}, commit {s}{s}).\n", .{ rows.len, history_path, stamp.date, stamp.commit, if (stamp.dirty) ", with uncommitted changes" else "" });
    try compare(out, old.rows, rows);
    var all: std.ArrayList(HistRow) = .empty;
    try all.appendSlice(arena, old.rows);
    for (rows) |r| try all.append(arena, .{ .stamp = stamp, .row = r });
    try trend(arena, out, all.items);
    try out.flush();
}

fn scoreOf(kind: ch.Kind, sc: ch.Score) f64 {
    return if (kind == .maze) sc.pixels else sc.value;
}

/// Marks each problem's Pareto front: no other row has a score at least as
/// high and a time at least as short, with one of them strictly better.
fn markFronts(rows: []Row) void {
    for (rows) |*a| {
        if (std.math.isNan(a.score)) continue;
        a.front = true;
        for (rows) |b| {
            if (!std.mem.eql(u8, a.problem, b.problem) or std.math.isNan(b.score)) continue;
            const no_worse = b.score >= a.score and b.secs <= a.secs;
            const better = b.score > a.score or b.secs < a.secs;
            if (no_worse and better) {
                a.front = false;
                break;
            }
        }
    }
}

fn collect(arena: std.mem.Allocator, rows: []const Row, problem: []const u8) ![]Row {
    var list: std.ArrayList(Row) = .empty;
    for (rows) |r| if (std.mem.eql(u8, r.problem, problem)) try list.append(arena, r);
    return list.items;
}

fn frontThenTime(_: void, a: Row, b: Row) bool {
    if (a.front != b.front) return a.front;
    if (a.front) return a.secs < b.secs;
    return a.score > b.score;
}

// ---- history ------------------------------------------------------------------

const HistRow = struct { stamp: Stamp, row: Row };

fn git(arena: std.mem.Allocator, io: std.Io, argv: []const []const u8) ?[]const u8 {
    const res = std.process.run(arena, io, .{ .argv = argv }) catch return null;
    return switch (res.term) {
        .exited => |code| if (code == 0) std.mem.trim(u8, res.stdout, " \r\n") else null,
        else => null,
    };
}

fn stampNow(arena: std.mem.Allocator, io: std.Io) !Stamp {
    const secs = std.Io.Clock.real.now(io).toSeconds();
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(secs, 0)) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    const date = try arena.print("{d}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2} UTC", .{ yd.year, md.month.numeric(), md.day_index + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour() });
    const commit = git(arena, io, &.{ "git", "rev-parse", "--short", "HEAD" }) orelse "unknown";
    const changes = git(arena, io, &.{ "git", "status", "--porcelain", "--untracked-files=no" });
    return .{ .date = date, .commit = commit, .dirty = if (changes) |c| c.len > 0 else true };
}

const Old = struct { text: []const u8, rows: []HistRow };

/// The history so far (empty when there is none yet). Rows that do not
/// parse are skipped.
fn readHistory(arena: std.mem.Allocator, io: std.Io) !Old {
    const text = std.Io.Dir.cwd().readFileAlloc(io, history_path, arena, .limited(256 << 20)) catch |err| switch (err) {
        error.FileNotFound => return .{ .text = "", .rows = &.{} },
        else => return err,
    };
    var rows: std.ArrayList(HistRow) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len == 0) continue;
        var f: [11][]const u8 = undefined;
        var it = std.mem.splitScalar(u8, line, '\t');
        var n: usize = 0;
        while (it.next()) |x| : (n += 1) {
            if (n == f.len) break;
            f[n] = x;
        }
        if (n != f.len) continue;
        const row: Row = .{
            .problem = f[3],
            .setting = f[4],
            .seeds = std.fmt.parseInt(usize, f[5], 10) catch continue,
            .score = std.fmt.parseFloat(f64, f[6]) catch continue,
            .sd = std.fmt.parseFloat(f64, f[7]) catch continue,
            .worst = std.fmt.parseFloat(f64, f[8]) catch continue,
            .secs = std.fmt.parseFloat(f64, f[9]) catch continue,
            .card = std.fmt.parseInt(usize, f[10], 10) catch continue,
        };
        try rows.append(arena, .{ .stamp = .{ .date = f[0], .commit = f[1], .dirty = std.mem.eql(u8, f[2], "yes") }, .row = row });
    }
    return .{ .text = text, .rows = rows.items };
}

/// Writes the old history back with this run's rows after it (a header
/// first when the file is new).
fn appendHistory(io: std.Io, old: []const u8, stamp: Stamp, rows: []const Row) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, history_dir);
    const file = try cwd.createFile(io, history_path, .{});
    defer file.close(io);
    var buf: [16384]u8 = undefined;
    var fw = file.writerStreaming(io, &buf);
    const w = &fw.interface;
    if (old.len == 0) try w.writeAll(header) else {
        try w.writeAll(old);
        if (old[old.len - 1] != '\n') try w.writeAll("\n");
    }
    for (rows) |r| {
        try w.print("{s}\t{s}\t{s}\t{s}\t{s}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{d:.3}\t{d}\n", .{ stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", r.problem, r.setting, r.seeds, r.score, r.sd, r.worst, r.secs, r.card });
    }
    try w.flush();
}

/// The latest earlier result of (problem, setting), if any.
fn previous(old: []const HistRow, r: Row) ?HistRow {
    var i = old.len;
    while (i > 0) {
        i -= 1;
        if (std.mem.eql(u8, old[i].row.problem, r.problem) and std.mem.eql(u8, old[i].row.setting, r.setting)) return old[i];
    }
    return null;
}

/// This run against the previous result of each setting.
fn compare(out: *std.Io.Writer, old: []const HistRow, rows: []const Row) !void {
    var better: usize = 0;
    var worse: usize = 0;
    var faster: usize = 0;
    var slower: usize = 0;
    var seen: usize = 0;
    try out.print("\n## Against the previous run\n\nScore moved: beyond twice the combined seed spread (and over 1e-4). Time moved: by more than {d:.0}%.\n\n| problem | setting | score before → now | s per run before → now | |\n| --- | --- | ---: | ---: | --- |\n", .{time_change * 100});
    for (rows) |r| {
        const p = previous(old, r) orelse continue;
        seen += 1;
        const n: f64 = @floatFromInt(@max(@min(r.seeds, p.row.seeds), 1));
        const spread = 2 * @sqrt((r.sd * r.sd + p.row.sd * p.row.sd) / n);
        const d = r.score - p.row.score;
        const moved_score = @abs(d) > @max(spread, 1e-4);
        const ratio = r.secs / @max(p.row.secs, 1e-9);
        const moved_time = ratio > 1 + time_change or ratio < 1.0 / (1.0 + time_change);
        if (moved_score) {
            if (d > 0) better += 1 else worse += 1;
        }
        if (moved_time) {
            if (ratio < 1) faster += 1 else slower += 1;
        }
        if (!moved_score and !moved_time) continue;
        try out.print("| {s} | {s} | {d:.4} → {d:.4} | {d:.2} → {d:.2} | {s}{s} |\n", .{
            r.problem,                                                  r.setting, p.row.score, r.score, p.row.secs, r.secs,
            if (moved_score) (if (d > 0) "score up " else "score DOWN ") else "", if (moved_time) (if (ratio < 1) "faster" else "slower") else "",
        });
    }
    if (seen == 0) {
        try out.print("| (first run: nothing to compare) | | | | |\n", .{});
        return;
    }
    try out.print("\n{d} settings compared: score up {d}, down {d}; faster {d}, slower {d}; the rest unchanged.\n", .{ seen, better, worse, faster, slower });
}

/// Each problem's best score, and the fastest setting within 0.5% of it
/// (of the error for scores near 1), per recorded run (the last 8).
fn trend(arena: std.mem.Allocator, out: *std.Io.Writer, all: []const HistRow) !void {
    // Runs in file order, keyed by (date, commit).
    var runs: std.ArrayList(Stamp) = .empty;
    for (all) |h| {
        const last = if (runs.items.len > 0) runs.items[runs.items.len - 1] else null;
        if (last == null or !std.mem.eql(u8, last.?.date, h.stamp.date) or !std.mem.eql(u8, last.?.commit, h.stamp.commit)) try runs.append(arena, h.stamp);
    }
    const first = runs.items.len -| 8;
    try out.print("\n## Trend: best score / fastest near-best setting's s per run\n\nNear-best: error within 1.005x of the best's (error = 1 − score).\n\n| problem |", .{});
    for (runs.items[first..]) |s| try out.print(" {s} {s}{s} |", .{ s.date, s.commit, if (s.dirty) "+" else "" });
    try out.print("\n| --- |", .{});
    for (runs.items[first..]) |_| try out.print(" ---: |", .{});
    try out.print("\n", .{});
    for (problems) |p| {
        try out.print("| {s} |", .{p.name});
        for (runs.items[first..]) |s| {
            var best: f64 = -std.math.inf(f64);
            for (all) |h| if (same(h.stamp, s) and std.mem.eql(u8, h.row.problem, p.name)) {
                best = @max(best, h.row.score);
            };
            var fast: f64 = std.math.inf(f64);
            for (all) |h| if (same(h.stamp, s) and std.mem.eql(u8, h.row.problem, p.name)) {
                if (1 - h.row.score <= 1.005 * (1 - best) + 1e-12) fast = @min(fast, h.row.secs);
            };
            if (std.math.isInf(best)) try out.print(" - |", .{}) else try out.print(" {d:.4} / {d:.1} s |", .{ best, fast });
        }
        try out.print("\n", .{});
    }
}

fn same(a: Stamp, b: Stamp) bool {
    return std.mem.eql(u8, a.date, b.date) and std.mem.eql(u8, a.commit, b.commit);
}

test "the front keeps only settings nothing beats on both score and time" {
    var rows = [_]Row{
        .{ .problem = "a", .setting = "slow best", .seeds = 3, .score = 0.99, .sd = 0, .worst = 0.99, .secs = 10, .card = 0 },
        .{ .problem = "a", .setting = "fast ok", .seeds = 3, .score = 0.90, .sd = 0, .worst = 0.9, .secs = 1, .card = 0 },
        .{ .problem = "a", .setting = "beaten", .seeds = 3, .score = 0.89, .sd = 0, .worst = 0.89, .secs = 2, .card = 0 },
        .{ .problem = "a", .setting = "tie on score, slower", .seeds = 3, .score = 0.90, .sd = 0, .worst = 0.9, .secs = 3, .card = 0 },
        .{ .problem = "b", .setting = "alone", .seeds = 3, .score = 0.1, .sd = 0, .worst = 0.1, .secs = 50, .card = 0 },
    };
    markFronts(&rows);
    try std.testing.expect(rows[0].front and rows[1].front and rows[4].front);
    try std.testing.expect(!rows[2].front and !rows[3].front);
}
