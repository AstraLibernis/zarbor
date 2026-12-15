// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Self-play on tic-tac-toe, round after round, until a ceiling, judged on
//! two numbers at once (like speed x accuracy).
//!
//! A value network learns how good a position is for X (+1 X wins, 0 a
//! draw, -1 O wins). Each round it plays `games` games against itself: X
//! takes the move to the highest value, O the lowest, a random move with
//! chance `explore`. Every position is labelled with how its game ended
//! (targets.lambdaReturn at `lambda`; 1 = the final result), the round goes
//! into a replay window of the last `window` rounds (data.Replay), and
//! training goes on from the current weights (fit, early stopping on a
//! held-back tenth, best point kept). Training uses only game results.
//!
//! Each round is judged on:
//!   optimal   the share of the 4,520 positions where the network's greedy
//!             move is optimal (the oracle, checkable.Tree, minimax)
//!   win rate  points against a random player, `match` games as X and as
//!             O (win 1, draw 1/2, loss 0): does it punish mistakes?
//! and their product. Also reported: losses to a perfect player (a solved
//! network loses none) and the share of positions whose winner the value
//! names. Rounds stop when the product has not improved by `min_gain` for
//! `patience` rounds, or at `max_rounds`. `ratchet`: a round whose product
//! falls is undone (the trainer goes back to the best round's weights;
//! the round's games stay in the window). The ratchet uses the oracle's
//! "optimal", so it lets the oracle steer training; without an oracle one
//! would ratchet on the win rate alone.
//!
//! Each of `seeds` runs (default 3) plays its own games from its own
//! starting weights (seed s: games from 7 + s, weights from 1 + s; seed 0
//! is the single run recorded before 2026-11-29), and the summary gives
//! the spread of the best product over them.
//!
//!   zig build neurons-selfplay && zig-out/bin/selfplay [--window=N] [--games=N] [--explore=F] [--lambda=F] [--seeds=N] [--ratchet] [--dry]

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const cli_args = @import("args");
const ck = zn.checkable;
const history = @import("history.zig");

const history_path = "docs/history/selfplay-two.tsv";
const header = "date\tcommit\tdirty\tconfig\tround\tpositions_kept\toptimal\twin_rate\tproduct\tkept\twinner_right\tlosses_as_x\tlosses_as_o\tsecs\tseed\n";
/// The header before `seed`: those runs were seed 0.
const header_v1 = "date\tcommit\tdirty\tconfig\tround\tpositions_kept\toptimal\twin_rate\tproduct\tkept\twinner_right\tlosses_as_x\tlosses_as_o\tsecs\n";

const Cfg = struct {
    games: usize = 500,
    window: usize = 10,
    explore: f32 = 0.2,
    lambda: f32 = 1,
    ratchet: bool = false,
    max_rounds: usize = 60,
    patience: usize = 6,
    min_gain: f64 = 0.001,
    steps: usize = 3000,
    match: usize = 200,
    seeds: usize = 3,
};

const layers = [_]zn.spec.Layer{ .{ .width = 128, .act = .relu }, .{ .width = 128, .act = .relu }, .{ .width = 128, .act = .relu }, .{ .width = 1, .act = .identity } };
const spec: zn.Spec = .{ .inputs = 19, .layers = &layers, .loss = .mse };

/// The network's current parameters, for playing and grading.
const Net = struct {
    params: []f32,
    acts: []f32,

    fn value(n: *Net, b: ck.Board) f32 {
        var x: [19]f32 = undefined;
        ck.encodeBoard(b, &x);
        var out: [1]f32 = undefined;
        zn.cpu.forward(spec, n.params, &x, 1, &out, n.acts);
        return out[0];
    }

    /// The side to move's best move by value (ties to the lowest cell),
    /// or a random legal one with chance `explore`.
    fn choose(n: *Net, b: ck.Board, r: ?std.Random, explore: f32) usize {
        var legal: [9]usize = undefined;
        var k: usize = 0;
        for (0..9) |i| if (b[i] == 0) {
            legal[k] = i;
            k += 1;
        };
        if (r) |rr| if (rr.float(f32) < explore) return legal[rr.uintLessThan(usize, k)];
        const x = ck.xToMove(b);
        var best = legal[0];
        var best_v: f32 = if (x) -std.math.inf(f32) else std.math.inf(f32);
        for (legal[0..k]) |i| {
            var nb = b;
            nb[i] = if (x) 1 else 2;
            const v = n.value(nb);
            if ((x and v > best_v) or (!x and v < best_v)) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }
};

fn resultForX(b: ck.Board) f32 {
    return switch (ck.winner(b)) {
        1 => 1,
        2 => -1,
        else => 0,
    };
}

/// One self-play game: every position after each move (and the empty
/// board) appended to xs, its final result for X to finals.
fn selfGame(gpa: std.mem.Allocator, n: *Net, r: std.Random, explore: f32, xs: *std.ArrayList(f32), finals: *std.ArrayList(f32), lens: *std.ArrayList(u32)) !void {
    var b: ck.Board = @splat(0);
    var steps: u32 = 0;
    var row: [19]f32 = undefined;
    while (true) {
        ck.encodeBoard(b, &row);
        try xs.appendSlice(gpa, &row);
        steps += 1;
        if (ck.gameOver(b)) break;
        const m = n.choose(b, r, explore);
        b[m] = if (ck.xToMove(b)) 1 else 2;
    }
    const res = resultForX(b);
    for (0..steps) |_| try finals.append(gpa, res);
    try lens.append(gpa, steps);
}

const Player = union(enum) {
    net: *Net,
    /// Picks at random among optimal moves.
    perfect: *const ck.Tree,
    random,

    fn move(p: Player, b: ck.Board, r: std.Random) usize {
        var pick: [9]usize = undefined;
        var k: usize = 0;
        switch (p) {
            .net => |n| return n.choose(b, null, 0),
            .perfect => |t| for (0..9) |i| if (t.optimal(b, i)) {
                pick[k] = i;
                k += 1;
            },
            .random => for (0..9) |i| if (b[i] == 0) {
                pick[k] = i;
                k += 1;
            },
        }
        return pick[r.uintLessThan(usize, k)];
    }
};

/// One game; X's points (win 1, draw 1/2, loss 0).
fn play(x: Player, o: Player, r: std.Random) f64 {
    var b: ck.Board = @splat(0);
    while (!ck.gameOver(b)) {
        const xm = ck.xToMove(b);
        const m = if (xm) x.move(b, r) else o.move(b, r);
        b[m] = if (xm) 1 else 2;
    }
    return switch (ck.winner(b)) {
        1 => 1,
        2 => 0,
        else => 0.5,
    };
}

/// Mean points of `p` against the random player, `games` as X and as O.
fn winRate(p: Player, r: std.Random, games: usize) f64 {
    var pts: f64 = 0;
    for (0..games) |_| {
        pts += play(p, .random, r);
        pts += 1 - play(.random, p, r);
    }
    return pts / @as(f64, @floatFromInt(2 * games));
}

const Grade = struct { optimal: f64, win_rate: f64, winner: f64, losses_x: usize, losses_o: usize };

fn grade(n: *Net, tree: *const ck.Tree, r: std.Random, match: usize) Grade {
    var ok: usize = 0;
    var moves_n: usize = 0;
    var win_ok: usize = 0;
    for (tree.positions.items) |b| {
        // Winner: the value's nearest of +1, 0, -1.
        const v = n.value(b);
        const said: i8 = if (v > 1.0 / 3.0) 1 else if (v < -1.0 / 3.0) -1 else 0;
        win_ok += @intFromBool(said == tree.valueOf(b));
        if (ck.gameOver(b)) continue;
        moves_n += 1;
        ok += @intFromBool(tree.optimal(b, n.choose(b, null, 0)));
    }
    var lx: usize = 0;
    var lo: usize = 0;
    for (0..match) |_| {
        lx += @intFromBool(play(.{ .net = n }, .{ .perfect = tree }, r) == 0);
        lo += @intFromBool(play(.{ .perfect = tree }, .{ .net = n }, r) == 1);
    }
    return .{
        .optimal = @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(moves_n)),
        .win_rate = winRate(.{ .net = n }, r, match),
        .winner = @as(f64, @floatFromInt(win_ok)) / @as(f64, @floatFromInt(tree.positions.items.len)),
        .losses_x = lx,
        .losses_o = lo,
    };
}

const Round = struct { round: usize, g: Grade, kept: bool };

pub fn main(init: std.process.Init) !void {
    version.answer(init, "selfplay");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [8192]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &w.interface;

    var cfg: Cfg = .{};
    var dry = false;
    const args = try init.minimal.args.toSlice(arena);
    var ai: usize = 1;
    while (ai < args.len) : (ai += 1) {
        const a, const v = switch (cli_args.parse(args[ai])) {
            .bare => |k| {
                if (std.mem.eql(u8, k, "dry")) {
                    dry = true;
                } else if (std.mem.eql(u8, k, "ratchet")) {
                    cfg.ratchet = true;
                } else return usage(out);
                continue;
            },
            .flag => |f| .{ f.key, f.val },
            .positional => return usage(out),
        };
        if (std.mem.eql(u8, a, "seeds")) cfg.seeds = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "window")) cfg.window = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "games")) cfg.games = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "explore")) cfg.explore = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "lambda")) cfg.lambda = try std.fmt.parseFloat(f32, v) else return usage(out);
    }
    if (cfg.seeds == 0 or cfg.window == 0 or cfg.games == 0 or !(cfg.explore >= 0 and cfg.explore <= 1) or !(cfg.lambda >= 0 and cfg.lambda <= 1)) return usage(out);
    if (dry) {
        cfg.max_rounds = 3;
        cfg.games = @min(cfg.games, 100);
        cfg.steps = 300;
        cfg.match = 20;
        cfg.seeds = @min(cfg.seeds, 2);
    }
    const config = try arena.print("window {d}, games {d}, explore {d}, lambda {d}{s}", .{ cfg.window, cfg.games, cfg.explore, cfg.lambda, if (cfg.ratchet) ", ratchet" else "" });

    const tree = try ck.Tree.build(gpa);
    defer tree.deinit(gpa);
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores -| 1)));
    defer pool.deinit();
    const stamp = try history.stampNow(arena, io);
    var lines: std.Io.Writer.Allocating = .init(arena);
    const results = try arena.alloc(Result, cfg.seeds);
    for (results, 0..) |*res, seed| res.* = try runSeed(gpa, arena, io, out, tree, pool, cfg, config, seed, stamp, &lines.writer);

    var bests = try arena.alloc(f64, cfg.seeds);
    try out.print("\n## Over {d} seeds\n\n| seed | rounds | best product | first round with no loss to perfect play | s |\n| ---: | ---: | ---: | ---: | ---: |\n", .{cfg.seeds});
    for (results, 0..) |res, seed| {
        bests[seed] = res.best;
        try out.print("| {d} | {d} | {d:.4} | ", .{ seed, res.rounds, res.best });
        if (res.solved_at) |sa| try out.print("{d}", .{sa}) else try out.print("never", .{});
        try out.print(" | {d:.1} |\n", .{res.secs});
    }
    var lo: f64 = std.math.inf(f64);
    var hi: f64 = -std.math.inf(f64);
    var sum: f64 = 0;
    for (bests) |b| {
        lo = @min(lo, b);
        hi = @max(hi, b);
        sum += b;
    }
    const mean = sum / @as(f64, @floatFromInt(bests.len));
    try out.print("\nBest product: mean {d:.4}, median {d:.4}, range {d:.4} to {d:.4}.\n", .{ mean, history.median(bests), lo, hi });
    if (dry) {
        try out.print("Dry run: nothing saved.\n", .{});
        return out.flush();
    }
    const old = try history.upgrade(arena, try history.read(arena, io, history_path), header_v1, header, "\t0");
    try history.write(io, history_path, header, old, lines.written());
    try out.print("Saved {d} seeds to {s} ({s}, commit {s}{s}).\n", .{ cfg.seeds, history_path, stamp.date, stamp.commit, stamp.note() });
    try out.flush();
}

const Result = struct { rounds: usize, best: f64, solved_at: ?usize, secs: f64 };

/// One self-play run from `seed`: its table to `out`, its rounds to `lines`.
fn runSeed(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, tree: *const ck.Tree, pool: *zn.cpu.Pool, cfg: Cfg, config: []const u8, seed: usize, stamp: history.Stamp, lines: *std.Io.Writer) !Result {
    var t: zn.Trainer = try .init(gpa, io, spec, &.{0.003}, 1 + seed, .{ .backend = .cpu, .pool = pool });
    defer t.deinit();
    var net: Net = .{ .params = try arena.alloc(f32, spec.paramCount()), .acts = try arena.alloc(f32, spec.totalWidth()) };
    try t.readParams(net.params);

    var replay: zn.data.Replay = .init(cfg.window, 19, 1);
    defer replay.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(7 + seed);
    const r = prng.random();
    // The trainer borrows the rows it trains on (CPU): keep the last
    // assembled rows until the next fit has replaced them.
    var kept_rows: ?zn.data.Rows = null;
    defer if (kept_rows) |*k| k.deinit(gpa);

    const perfect_rate = winRate(.{ .perfect = tree }, r, 2000);
    try out.print("# Self-play on tic-tac-toe, two stats ({s}; seed {d})\n\nTraining sees only game results. optimal: share of the 4,520 positions given an optimal move (the oracle); win rate: points against a random player, {d} games as X and as O (a perfect player that picks any optimal move scores {d:.3}); product: optimal x win rate. Also: the share of the 5,478 positions whose winner the value names, and losses to a perfect player in {d} games as X / as O.\n\n| round | positions kept | optimal | win rate | product | | winner | losses as X | losses as O | s |\n| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |\n", .{ config, seed, cfg.match, perfect_rate, cfg.match });
    const g0 = grade(&net, tree, r, cfg.match);
    try out.print("| 0 (untrained) | 0 | {d:.4} | {d:.4} | {d:.4} | | {d:.4} | {d} | {d} | |\n", .{ g0.optimal, g0.win_rate, g0.optimal * g0.win_rate, g0.winner, g0.losses_x, g0.losses_o });
    try out.flush();

    var rounds: std.ArrayList(Round) = .empty;
    var best = g0.optimal * g0.win_rate;
    var best_state = try t.snapshot(gpa);
    defer best_state.deinit(gpa);
    var since_best: usize = 0;
    var round: usize = 0;
    var solved_at: ?usize = null;
    const t_all = std.Io.Clock.awake.now(io);
    while (round < cfg.max_rounds and since_best < cfg.patience) {
        round += 1;
        const t0 = std.Io.Clock.awake.now(io);
        // Play.
        var xs: std.ArrayList(f32) = .empty;
        defer xs.deinit(gpa);
        var finals: std.ArrayList(f32) = .empty;
        defer finals.deinit(gpa);
        var lens: std.ArrayList(u32) = .empty;
        defer lens.deinit(gpa);
        for (0..cfg.games) |_| try selfGame(gpa, &net, r, cfg.explore, &xs, &finals, &lens);
        const rows = finals.items.len;
        // Targets: the lambda-return from X's side (one value for both
        // players, so not alternating).
        const next = try gpa.alloc(f32, rows);
        defer gpa.free(next);
        for (0..rows) |i| {
            if (cfg.lambda < 1 and i + 1 < rows) {
                var b: ck.Board = undefined;
                const nx = xs.items[(i + 1) * 19 ..][0..19];
                for (0..9) |c| b[c] = if (nx[c] == 1) 1 else if (nx[9 + c] == 1) 2 else 0;
                next[i] = net.value(b);
            } else next[i] = 0;
        }
        const ys = try gpa.alloc(f32, rows);
        defer gpa.free(ys);
        zn.targets.lambdaReturn(.{ .final = finals.items, .next_value = next, .lens = lens.items, .alternating = false }, cfg.lambda, ys);
        try replay.add(gpa, xs.items, ys, rows);
        // Train on the window, from the current weights.
        const all = try replay.assemble(gpa);
        _ = try zn.fit.fit(gpa, &t, all.x, all.y, all.rows, .{ .steps = cfg.steps, .batch = 64, .holdout = 0.1, .patience = 20, .seed = round });
        if (kept_rows) |*k| k.deinit(gpa);
        kept_rows = all;
        try t.readParams(net.params);
        const g = grade(&net, tree, r, cfg.match);
        const product = g.optimal * g.win_rate;
        // Better: the new best. Worse with the ratchet: undo the round.
        var kept = true;
        if (product > best + cfg.min_gain) {
            best = product;
            since_best = 0;
            try t.save(&best_state);
        } else {
            since_best += 1;
            if (cfg.ratchet and product < best) {
                try t.restore(&best_state);
                try t.readParams(net.params);
                kept = false;
            }
        }
        const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        try out.print("| {d} | {d} | {d:.4} | {d:.4} | {d:.4} | {s} | {d:.4} | {d} | {d} | {d:.1} |\n", .{ round, replay.count(), g.optimal, g.win_rate, product, if (kept) "" else "undone", g.winner, g.losses_x, g.losses_o, secs });
        try out.flush();
        try lines.print("{s}\t{s}\t{s}\t{s}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{s}\t{d:.6}\t{d}\t{d}\t{d:.2}\t{d}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), config, round, replay.count(), g.optimal, g.win_rate, product, if (kept) "yes" else "no", g.winner, g.losses_x, g.losses_o, secs, seed });
        try rounds.append(arena, .{ .round = round, .g = g, .kept = kept });
        if (solved_at == null and g.losses_x == 0 and g.losses_o == 0) solved_at = round;
    }
    const total = @as(f64, @floatFromInt(t_all.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    // The front over rounds: no other round is at least as good on both.
    try out.print("\n## The front over rounds (optimal x win rate)\n\n| round | optimal | win rate | losses as X / as O |\n| ---: | ---: | ---: | --- |\n", .{});
    for (rounds.items) |a| {
        var dominated = false;
        for (rounds.items) |b| {
            if (b.g.optimal >= a.g.optimal and b.g.win_rate >= a.g.win_rate and (b.g.optimal > a.g.optimal or b.g.win_rate > a.g.win_rate)) dominated = true;
        }
        if (!dominated) try out.print("| {d} | {d:.4} | {d:.4} | {d} / {d} |\n", .{ a.round, a.g.optimal, a.g.win_rate, a.g.losses_x, a.g.losses_o });
    }
    try out.print("\n{d} rounds in {d:.1} s; best product {d:.4}; ", .{ round, total, best });
    if (solved_at) |sa| try out.print("first round with no loss to the perfect player: {d}.\n", .{sa}) else try out.print("it lost to the perfect player in every round.\n", .{});
    try out.flush();
    return .{ .rounds = round, .best = best, .solved_at = solved_at, .secs = total };
}

fn usage(out: *std.Io.Writer) !void {
    try out.print("usage: selfplay [--window=N] [--games=N] [--explore=F] [--lambda=F] [--seeds=N] [--ratchet] [--dry]\n", .{});
    try out.flush();
    std.process.exit(2);
}

test {
    _ = history;
}
