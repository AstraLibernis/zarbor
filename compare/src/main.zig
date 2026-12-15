// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `compare`: the family's engines on the same table and the same folds, side by side
//! (docs/PLAN.md section 8, F3). It works through run records (docs/runs.md), so it compares
//! whatever wrote one.
//!
//!     compare TABLE.csv ANSWER [options]   train the four models, then compare them
//!     compare records DIR...               compare run records made earlier

const std = @import("std");
const version = @import("version");
const cli_args = @import("args");
const router = @import("router");
const record = @import("record");
const load = @import("load.zig");
const scores = @import("scores.zig");
const run = @import("run.zig");
const agree = @import("agree.zig");
const relied = @import("relied.zig");
const page = @import("page.zig");

const usage =
    \\usage: compare TABLE.csv ANSWER [options]
    \\       compare records DIR...
    \\       compare --version
    \\
    \\compare TABLE.csv ANSWER trains boosted trees, a random forest, the linear model and the
    \\default network on the table, each by its own program, on the same 5 folds under fold
    \\seeds 1 to 3, and prints them side by side.
    \\
    \\  --drop=COLUMN      a column no model is given; repeatable
    \\  --pos-label=NAME   the class of a text answer that counts as 1 (trees)
    \\  --fold-seeds=N     fold seeds 1 to N (default 3; with 1 there is no noise floor)
    \\  --models=LIST      some of gbdt,forest,linear,network (default all four)
    \\  --runs=DIR         where the records and logs go (default: a new folder
    \\                     compare-<date>-<time> in the family's runs folder)
    \\  --page=FILE        the page (default: compare.html in the runs folder)
    \\
    \\compare records DIR... compares run records made earlier: each DIR is a record (a folder
    \\with run.csv and predictions.csv) or a folder of records. With --page=FILE it also
    \\writes the page.
    \\
    \\The page is one HTML file with everything the report prints: open it in a browser.
    \\
    \\Records must be of one data file and answer column, with the same folds under each fold
    \\seed; anything else is refused with the reason. Two-class answers only for now.
    \\
;

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.log.err("compare: " ++ fmt, args);
    std.process.exit(1);
}

/// An argument compare does not take: the reason, the usage, exit 2.
fn unknown(io: std.Io, a: []const u8) noreturn {
    std.log.err("compare: unknown argument '{s}'", .{a});
    usageExit(io);
}

fn usageExit(io: std.Io) noreturn {
    var buf: [2048]u8 = undefined;
    var stderr = std.Io.File.stderr().writerStreaming(io, &buf);
    stderr.interface.writeAll(usage) catch {}; // zsnag:ok stderr closed: nothing left to tell
    stderr.interface.flush() catch {}; // zsnag:ok as above
    std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
    version.answer(init, "compare");
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &stdout.interface;
    if (args.len < 3) usageExit(io);

    var dirs: []const []const u8 = args[2..];
    var page_path: ?[]const u8 = null;
    if (std.mem.eql(u8, args[1], "records")) {
        var given: std.ArrayList([]const u8) = .empty;
        for (args[2..]) |a| {
            switch (cli_args.parse(a)) {
                .flag => |f| if (std.mem.eql(u8, f.key, "page")) {
                    page_path = f.val;
                } else unknown(io, a),
                .bare => unknown(io, a),
                .positional => |d| try given.append(arena, d),
            }
        }
        dirs = given.items;
        if (dirs.len == 0) usageExit(io);
    } else {
        var opt: run.Options = .{ .table = args[1], .answer = args[2], .runs = "" };
        var drop: std.ArrayList([]const u8) = .empty;
        var models: std.ArrayList(run.Kind) = .empty;
        for (args[3..]) |a| {
            const k, const v = switch (cli_args.parse(a)) {
                .flag => |f| .{ f.key, f.val },
                .bare, .positional => unknown(io, a),
            };
            if (std.mem.eql(u8, k, "drop")) {
                try drop.append(arena, v);
            } else if (std.mem.eql(u8, k, "pos-label")) {
                opt.pos_label = v;
            } else if (std.mem.eql(u8, k, "runs")) {
                opt.runs = v;
            } else if (std.mem.eql(u8, k, "page")) {
                page_path = v;
            } else if (std.mem.eql(u8, k, "fold-seeds")) {
                opt.fold_seeds = std.fmt.parseInt(u32, v, 10) catch 0;
                if (opt.fold_seeds == 0 or opt.fold_seeds > 100) fail("--fold-seeds={s}: a whole number from 1 to 100", .{v});
            } else if (std.mem.eql(u8, k, "models")) {
                var it = std.mem.splitScalar(u8, v, ',');
                while (it.next()) |name| try models.append(arena, run.Kind.parse(name) orelse fail("--models: no model '{s}' (gbdt, forest, linear, network)", .{name}));
            } else unknown(io, a);
        }
        opt.drop = drop.items;
        if (models.items.len != 0) opt.models = models.items;
        if (opt.runs.len == 0) {
            const t = record.utc(std.Io.Timestamp.now(io, .real).toSeconds());
            const root = try router.locate(arena, init.environ_map, "runs");
            opt.runs = try arena.print("{s}/compare-{d:0>4}{d:0>2}{d:0>2}-{d:0>2}{d:0>2}{d:0>2}", .{ root, t.year, t.month, t.day, t.hour, t.minute, t.second });
        }

        var err_buf: [1024]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(io, &err_buf);
        const bin = try std.process.executableDirPathAlloc(io, arena);
        var failure: run.Failure = .{};
        run.runAll(arena, io, &stderr.interface, try run.calls(arena, bin, opt), opt.runs, &failure) catch |e| switch (e) {
            error.EngineFailed => fail("{s}", .{failure.text}),
            else => return e,
        };
        dirs = try arena.dupe([]const u8, &.{opt.runs});
        if (page_path == null) page_path = try std.Io.Dir.path.join(arena, &.{ opt.runs, "compare.html" });
        try out.print("Records and logs: {s}\n\n", .{opt.runs});
    }

    var problem: load.Problem = .{};
    const loaded = load.load(init.gpa, arena, io, dirs, &problem) catch |e| switch (e) {
        error.Refused => fail("{s}", .{problem.text}),
        else => return e,
    };
    const table = try scores.measure(init.gpa, arena, &loaded);
    try scores.write(out, &loaded, &table);
    const agreement = try agree.measure(arena, &loaded);
    try agree.write(out, &loaded, &agreement);
    const reliance = try relied.measure(init.gpa, arena, io, &loaded);
    try relied.write(out, &loaded, &reliance);
    if (page_path) |path| {
        page.writeFile(arena, io, path, &loaded, &table, &agreement, &reliance) catch |e| fail("the page {s} could not be written ({t})", .{ path, e });
        try out.print("\nPage: {s}\n", .{path});
    }
    try out.flush();
}

test {
    _ = load;
    _ = scores;
    _ = run;
    _ = agree;
    _ = relied;
    _ = page;
}
