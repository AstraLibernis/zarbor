// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Running the engines: each model is trained by its own program (the binaries beside
//! `compare`), on the same table, with the same fold seeds, each leaving run records in one
//! folder. compare links no engine; what the programs print goes to a log beside the records.
//!
//! The four models of a plain `compare TABLE ANSWER` (owner, 2026-12-04): boosted trees, random
//! forest and the linear model through `zarbor cv`, the default network through `tablecv`, all
//! on their defaults, 5 folds, fold seeds 1 to 3.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Kind = enum {
    gbdt,
    forest,
    linear,
    network,

    pub const all = [_]Kind{ .gbdt, .forest, .linear, .network };

    pub fn parse(s: []const u8) ?Kind {
        return std.meta.stringToEnum(Kind, s);
    }
};

pub const Options = struct {
    table: []const u8,
    answer: []const u8,
    /// Columns no model is given.
    drop: []const []const u8 = &.{},
    /// Trees only: the class of a text answer that counts as 1.
    pos_label: ?[]const u8 = null,
    /// Fold seeds 1 to this.
    fold_seeds: u32 = 3,
    models: []const Kind = &Kind.all,
    /// Where the records and logs go.
    runs: []const u8,
};

/// One program call: what it trains, its arguments, and the log its output goes to.
pub const Call = struct {
    kind: Kind,
    argv: []const []const u8,
    log: []const u8,
};

/// The calls `opt` asks for, in order. `bin` is the folder of the engines' programs.
pub fn calls(arena: Allocator, bin: []const u8, opt: Options) ![]Call {
    var out: std.ArrayList(Call) = .empty;
    for (opt.models) |kind| switch (kind) {
        // Trees and the linear model: one call, the fold seeds as repeats of fold seed 1.
        .gbdt, .forest, .linear => {
            var argv: std.ArrayList([]const u8) = .empty;
            try argv.appendSlice(arena, &.{
                try std.Io.Dir.path.join(arena, &.{ bin, "zarbor" }),
                "cv",
                opt.table,
                try arena.print("--label={s}", .{opt.answer}),
                try arena.print("--algo={s}", .{switch (kind) {
                    .gbdt => "gbdt",
                    .forest => "random_forest",
                    .linear => "linear",
                    .network => unreachable,
                }}),
                "--eval_metric=accuracy",
                "--fold-seed=1",
                try arena.print("--repeats={d}", .{opt.fold_seeds}),
                try arena.print("--runs={s}", .{opt.runs}),
            });
            if (opt.pos_label) |p| try argv.append(arena, try arena.print("--pos-label={s}", .{p}));
            for (opt.drop) |d| try argv.append(arena, try arena.print("--drop={s}", .{d}));
            try out.append(arena, .{ .kind = kind, .argv = argv.items, .log = try arena.print("{s}/{t}.log", .{ opt.runs, kind }) });
        },
        // The network: one call per fold seed (three starts each), the one default setup.
        .network => for (1..opt.fold_seeds + 1) |seed| {
            var argv: std.ArrayList([]const u8) = .empty;
            try argv.appendSlice(arena, &.{
                try std.Io.Dir.path.join(arena, &.{ bin, "tablecv" }),
                opt.table,
                opt.answer,
                try arena.print("--runs={s}", .{opt.runs}),
                "--bins=0",
                "--fourier=0",
                try arena.print("--fold_seed={d}", .{seed}),
            });
            for (opt.drop) |d| try argv.append(arena, try arena.print("--drop={s}", .{d}));
            try out.append(arena, .{ .kind = kind, .argv = argv.items, .log = try arena.print("{s}/network-seed{d}.log", .{ opt.runs, seed }) });
        },
    };
    return out.items;
}

pub const Failure = struct {
    text: []const u8 = "",
};

/// Runs every call in turn (each engine uses every core itself), one line per call on
/// `progress`. A program that cannot start or does not exit with 0 stops the run:
/// `error.EngineFailed`, the reason in `failure`.
pub fn runAll(arena: Allocator, io: std.Io, progress: *std.Io.Writer, list: []const Call, runs: []const u8, failure: *Failure) !void {
    try std.Io.Dir.cwd().createDirPath(io, runs);
    for (list) |call| {
        try progress.print("compare: {t}: {s}", .{ call.kind, std.Io.Dir.path.basename(call.argv[0]) });
        for (call.argv[1..]) |a| try progress.print(" {s}", .{a});
        try progress.writeAll("\n");
        try progress.flush();

        const log = try std.Io.Dir.cwd().createFile(io, call.log, .{});
        defer log.close(io);
        const t0 = std.Io.Timestamp.now(io, .awake);
        var child = std.process.spawn(io, .{ .argv = call.argv, .stdin = .ignore, .stdout = .{ .file = log }, .stderr = .inherit }) catch |e| {
            failure.text = try arena.print("{s} could not be started ({t}); the engines' programs are expected beside compare (zig build -Doptimize=ReleaseFast)", .{ call.argv[0], e });
            return error.EngineFailed;
        };
        const term = try child.wait(io);
        const secs = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).nanoseconds - t0.nanoseconds)) / 1e9;
        if (!(term == .exited and term.exited == 0)) {
            failure.text = try arena.print("{t} failed ({f}); its output is in {s}", .{ call.kind, term, call.log });
            return error.EngineFailed;
        }
        try progress.print("compare: {t}: done in {d:.1} s\n", .{ call.kind, secs });
        try progress.flush();
    }
}

test "the calls: trees take the fold seeds as repeats, the network one call per fold seed" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const list = try calls(arena, "/bin-dir", .{ .table = "t.csv", .answer = "y", .drop = &.{"id"}, .pos_label = "yes", .fold_seeds = 2, .models = &.{ .forest, .network }, .runs = "out" });
    try std.testing.expectEqual(3, list.len);
    const want_trees = [_][]const u8{ "/bin-dir/zarbor", "cv", "t.csv", "--label=y", "--algo=random_forest", "--eval_metric=accuracy", "--fold-seed=1", "--repeats=2", "--runs=out", "--pos-label=yes", "--drop=id" };
    try std.testing.expectEqual(want_trees.len, list[0].argv.len);
    for (want_trees, list[0].argv) |w, a| try std.testing.expectEqualStrings(w, a);
    const want_net = [_][]const u8{ "/bin-dir/tablecv", "t.csv", "y", "--runs=out", "--bins=0", "--fourier=0", "--fold_seed=2", "--drop=id" };
    try std.testing.expectEqual(want_net.len, list[2].argv.len);
    for (want_net, list[2].argv) |w, a| try std.testing.expectEqualStrings(w, a);
    try std.testing.expectEqualStrings("out/forest.log", list[0].log);
    try std.testing.expectEqualStrings("out/network-seed2.log", list[2].log);
}
