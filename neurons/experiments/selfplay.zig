// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Self-play on tic-tac-toe, round after round, until a ceiling, graded by
//! an exact oracle the network never sees.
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
//! After every round the oracle (checkable.Tree, minimax over every
//! position) grades the network: the share of the 4,520 positions where
//! its greedy move is optimal, the share of the 5,478 where its value
//! names the right winner, and how many of `match` games it loses to a
//! perfect player, as X and as O (a solved network loses none). Rounds
//! stop when the best-move share has not improved by `min_gain` for
//! `patience` rounds, or at `max_rounds`. Every round goes to
//! docs/history/selfplay.tsv.
//!
//!   zig build selfplay -Doptimize=ReleaseFast && zig-out/bin/selfplay [window N] [games N] [explore F] [lambda F] [dry]

const std = @import("std");
const zn = @import("zneuro");
const ck = zn.checkable;
const history = @import("history.zig");

const history_dir = "docs/history";
const history_path = "docs/history/selfplay.tsv";
const header = "date\tcommit\tdirty\tconfig\tround\tpositions_kept\tmoves_right\twinner_right\tlosses_as_x\tlosses_as_o\tsecs\n";

const Cfg = struct {
    games: usize = 500,
    window: usize = 10,
    explore: f32 = 0.2,
    lambda: f32 = 1,
    max_rounds: usize = 40,
    patience: usize = 4,
    min_gain: f64 = 0.001,
    steps: usize = 3000,
    match: usize = 200,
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

/// A game of the network (greedy) against a perfect player who picks at
/// random among optimal moves. True when the network loses.
fn loses(n: *Net, tree: *const ck.Tree, r: std.Random, net_is_x: bool) bool {
    var b: ck.Board = @splat(0);
    while (!ck.gameOver(b)) {
        const x = ck.xToMove(b);
        const m = if (x == net_is_x) n.choose(b, null, 0) else blk: {
            var opt: [9]usize = undefined;
            var k: usize = 0;
            for (0..9) |i| if (tree.optimal(b, i)) {
                opt[k] = i;
                k += 1;
            };
            break :blk opt[r.uintLessThan(usize, k)];
        };
        b[m] = if (x) 1 else 2;
    }
    const w = ck.winner(b);
    return (net_is_x and w == 2) or (!net_is_x and w == 1);
}

const Grade = struct { moves: f64, winner: f64, losses_x: usize, losses_o: usize };

fn grade(n: *Net, tree: *const ck.Tree, r: std.Random, match: usize) Grade {
    var moves_ok: usize = 0;
    var moves_n: usize = 0;
    var win_ok: usize = 0;
    for (tree.positions.items) |b| {
        // Winner: the value's nearest of +1, 0, -1.
        const v = n.value(b);
        const said: i8 = if (v > 1.0 / 3.0) 1 else if (v < -1.0 / 3.0) -1 else 0;
        win_ok += @intFromBool(said == tree.valueOf(b));
        if (ck.gameOver(b)) continue;
        moves_n += 1;
        moves_ok += @intFromBool(tree.optimal(b, n.choose(b, null, 0)));
    }
    var lx: usize = 0;
    var lo: usize = 0;
    for (0..match) |_| {
        lx += @intFromBool(loses(n, tree, r, true));
        lo += @intFromBool(loses(n, tree, r, false));
    }
    return .{
        .moves = @as(f64, @floatFromInt(moves_ok)) / @as(f64, @floatFromInt(moves_n)),
        .winner = @as(f64, @floatFromInt(win_ok)) / @as(f64, @floatFromInt(tree.positions.items.len)),
        .losses_x = lx,
        .losses_o = lo,
    };
}

pub fn main(init: std.process.Init) !void {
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
        const a = args[ai];
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
            continue;
        }
        if (ai + 1 >= args.len) return usage(out);
        const v = args[ai + 1];
        ai += 1;
        if (std.mem.eql(u8, a, "window")) cfg.window = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "games")) cfg.games = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "explore")) cfg.explore = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "lambda")) cfg.lambda = try std.fmt.parseFloat(f32, v) else return usage(out);
    }
    if (cfg.window == 0 or cfg.games == 0 or !(cfg.explore >= 0 and cfg.explore <= 1) or !(cfg.lambda >= 0 and cfg.lambda <= 1)) return usage(out);
    if (dry) {
        cfg.max_rounds = 3;
        cfg.games = @min(cfg.games, 100);
        cfg.steps = 300;
        cfg.match = 20;
    }
    const config = try arena.print("window {d}, games {d}, explore {d}, lambda {d}", .{ cfg.window, cfg.games, cfg.explore, cfg.lambda });

    const tree = try ck.Tree.build(gpa);
    defer tree.deinit(gpa);
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    var t: zn.Trainer = try .init(gpa, io, spec, &.{0.003}, 1, .{ .backend = .cpu, .pool = pool });
    defer t.deinit();
    var net: Net = .{ .params = try arena.alloc(f32, spec.paramCount()), .acts = try arena.alloc(f32, spec.totalWidth()) };
    try t.readParams(net.params);

    var replay: zn.data.Replay = .init(cfg.window, 19, 1);
    defer replay.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    // The trainer borrows the rows it trains on (CPU): keep the last
    // assembled rows until the next fit has replaced them.
    var kept: ?zn.data.Rows = null;
    defer if (kept) |*k| k.deinit(gpa);

    try out.print("# Self-play on tic-tac-toe ({s})\n\nTraining sees only game results; the oracle grades every round on every position. moves: share of the 4,520 positions given an optimal move; winner: share of the 5,478 whose winner the value names; losses: of {d} games against a perfect player, as X / as O.\n\n| round | positions kept | moves | winner | losses as X | losses as O | s |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n", .{ config, cfg.match });
    const g0 = grade(&net, tree, r, cfg.match);
    try out.print("| 0 (untrained) | 0 | {d:.4} | {d:.4} | {d} | {d} | |\n", .{ g0.moves, g0.winner, g0.losses_x, g0.losses_o });
    try out.flush();

    const stamp = try history.stampNow(arena, io);
    var lines: std.Io.Writer.Allocating = .init(arena);
    var best_moves = g0.moves;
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
            var b: ck.Board = undefined;
            // Decode the next row's board for its value (unused at lambda 1).
            if (cfg.lambda < 1 and i + 1 < rows) {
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
        if (kept) |*k| k.deinit(gpa);
        kept = all;
        try t.readParams(net.params);
        const g = grade(&net, tree, r, cfg.match);
        const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        try out.print("| {d} | {d} | {d:.4} | {d:.4} | {d} | {d} | {d:.1} |\n", .{ round, replay.count(), g.moves, g.winner, g.losses_x, g.losses_o, secs });
        try out.flush();
        try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{d}\t{d}\t{d:.2}\n", .{ stamp.date, stamp.commit, if (stamp.dirty) "yes" else "no", config, round, replay.count(), g.moves, g.winner, g.losses_x, g.losses_o, secs });
        if (solved_at == null and g.losses_x == 0 and g.losses_o == 0) solved_at = round;
        if (g.moves > best_moves + cfg.min_gain) {
            best_moves = g.moves;
            since_best = 0;
        } else since_best += 1;
    }
    const total = @as(f64, @floatFromInt(t_all.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    try out.print("\n{d} rounds in {d:.1} s; best moves {d:.4}; ", .{ round, total, best_moves });
    if (solved_at) |sa| try out.print("first round with no loss to the perfect player: {d}.\n", .{sa}) else try out.print("it still lost to the perfect player.\n", .{});
    if (dry) {
        try out.print("Dry run: nothing saved.\n", .{});
        return out.flush();
    }
    const old = try history.read(arena, io, history_path);
    try history.write(io, history_dir, history_path, header, old, lines.written());
    try out.print("Saved {d} rounds to {s} ({s}, commit {s}{s}).\n", .{ round, history_path, stamp.date, stamp.commit, if (stamp.dirty) ", with uncommitted changes" else "" });
    try out.flush();
}

fn usage(out: *std.Io.Writer) !void {
    try out.print("usage: selfplay [window N] [games N] [explore F] [lambda F] [dry]\n", .{});
    try out.flush();
}

test {
    _ = history;
}
