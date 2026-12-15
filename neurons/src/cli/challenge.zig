// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro challenge KIND LEVEL`: a problem with a known answer, trained and scored.

const std = @import("std");
const zneuro = @import("zneuro");
const shared = @import("shared.zig");
const TrainOpts = shared.TrainOpts;
const parseOptions = shared.parseOptions;
const Place = shared.Place;
const printRun = shared.printRun;

pub const challenge_usage =
    \\usage: zneuro challenge spirals|maze|galaxy|noisy|smooth|life|rule|tictactoe|brackets|connect|parity|sorting|volume|history LEVEL [--rows=N] [train options]
    \\  a problem with a known answer, trained with the same options as
    \\  `zneuro train` (no DATA, --inputs or --loss) and scored exactly:
    \\  spirals LEVEL arms: share of test points right
    \\  maze LEVEL cells per side: share right, pixel centres right, redrawn exactly?
    \\  galaxy LEVEL = windings x 2: share of the variance explained (1 is perfect)
    \\  noisy LEVEL x 100 rows with noise, 5 inputs: share of the true function explained
    \\  smooth LEVEL x 1000 clean rows, 4 inputs: share of the variance explained
    \\  life LEVEL x LEVEL board, next generation: cells right, boards entirely right
    \\       e.g. zneuro challenge life 8 --blocks=16,16 --layers=none
    \\  rule LEVEL = 0 square (Life), 1 plus, 2 x, 3 star reach 2, 4 wind; 10x10 boards
    \\       100-199: random neighbourhoods in a 5x5 window
    \\  volume LEVEL = 0 3D Life B5/S45 (26 neighbours), 1 faces (6), 2 edges (12),
    \\       3 corners (8); needing the whole volume: 4 births only under 20% alive,
    \\       5 survivors die over 30% alive, 6 flip all when the total is odd;
    \\       a stack of boards, --grid=DxHxWx1 (default 8x8x8x1);
    \\       e.g. zneuro challenge volume 0 --blocks=16 --block-solid=cube --layers=none
    \\  history LEVEL = 0 plain Life, 1 Life with memory, 2 Life over space and time:
    \\       the next 8x8 board from the last three, stacked as a volume 3 deep
    \\       e.g. zneuro challenge history 1 --blocks=16 --block-solid=cube --layers=none
    \\  exact answers, tested on every input where the space allows:
    \\  tictactoe 0: who wins with perfect play (all 5,478 positions); 1: a best move (4,520)
    \\  brackets L: is a string of L brackets balanced (all 2^L strings)
    \\  connect N: are two marked cells joined on an NxN grid; 100+N: how many open regions
    \\  parity N: is the number of ones in N bits odd (all 2^N)
    \\  sorting K: the rank of each of K numbers (every ordering)
    \\       e.g. zneuro challenge rule 3 --blocks=8,8 --layers=none --batch=16
    \\  --rows=N               training rows for the pictures (default 20000; 5000 test rows)
    \\  e.g. zneuro challenge maze 16 --fourier=6 --layers=128,128,128 --schedule=cosine
    \\
;

pub fn challenge(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const usage_err = struct {
        fn f(o: *std.Io.Writer, e: anyerror) !void {
            try o.print("{s}\n{s}", .{ @errorName(e), challenge_usage });
            return error.Usage;
        }
    }.f;
    if (args.len < 2) return usage_err(out, error.MissingChallenge);
    const kind = std.meta.stringToEnum(zneuro.challenges.Kind, args[0]) orelse return usage_err(out, error.UnknownChallenge);
    const level = std.fmt.parseInt(u32, args[1], 10) catch |e| return usage_err(out, e);
    var o: TrainOpts = .{};
    parseOptions(arena, out, args[2..], &o) catch |e| return usage_err(out, e);
    var c: zneuro.challenges.Challenge = .{ .kind = kind, .level = level };
    if (o.rows > 0) c.rows = o.rows;
    // volume: --grid DxHxWx1 sets the stack's shape (default 8x8x8).
    if (kind == .volume) if (o.recipe.grid) |g| {
        c.vol = .{ g.d, g.h, g.w };
    };
    var set = zneuro.challenges.make(gpa, c) catch |e| return usage_err(out, e);
    defer set.deinit(gpa);
    var place: Place = try .open(gpa, o.backend);
    defer place.close(gpa);
    var tr = try set.train(gpa, io, o.recipe, place.where());
    defer tr.deinit(gpa);
    const sc = try zneuro.challenges.score(gpa, &set, &tr);
    try out.print("{t} {d}: {d} training rows, inputs {d} ({d} after encoding), on the {t}\n", .{ kind, level, set.challenge.rows, set.inputs, tr.spec.inputs, o.backend });
    try printRun(out, &tr, o.recipe.keep_best);
    switch (kind) {
        .spirals => try out.print("test: {d:.4} right (chance {d:.4})\n", .{ sc.value, 1 / @as(f64, @floatFromInt(level)) }),
        .maze => try out.print("test: {d:.4} right; pixel centres {d:.4} right; redrawn exactly: {s}\n", .{ sc.value, sc.pixels, if (sc.redrawn) "yes" else "no" }),
        .galaxy, .noisy, .smooth => try out.print("test: {d:.4} of the variance explained (error {d:.4} of it)\n", .{ sc.value, sc.unexplained }),
        .life, .rule => try out.print("test: {d:.4} of cells right; {d:.4} of boards entirely right\n", .{ sc.value, sc.whole }),
        .volume => try out.print("test: {d:.4} of cells right; {d:.4} of volumes entirely right\n", .{ sc.value, sc.whole }),
        .history => try out.print("test: {d:.4} of the next board's cells right; {d:.4} of boards entirely right\n", .{ sc.value, sc.whole }),
        .sorting => try out.print("test (every ordering): {d:.4} of items ranked right; {d:.4} of lists entirely right\n", .{ sc.value, sc.whole }),
        .tictactoe, .brackets, .connect, .parity => try out.print("test ({d} rows{s}): {d:.4} right, balanced over the classes; {d:.4} of rows right\n", .{ set.challenge.test_rows, if (kind == .connect) "" else ", every input", sc.value, sc.whole }),
    }
    if (set.seen.len > 0) {
        if (sc.unseen_rows == 0)
            try out.print("  training drew every test input: no unseen inputs to test generalisation on\n", .{})
        else
            try out.print("  on the {d} test inputs training never drew: {d:.4} right; {d:.4} entirely right\n", .{ sc.unseen_rows, sc.unseen, sc.unseen_whole });
    }
}
