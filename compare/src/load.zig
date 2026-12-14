// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Run records read for comparison (docs/runs.md): records of any engine are grouped into
//! models and fold seeds, and refused unless they are about the same thing: one data file (by
//! sha256), one answer column, the same rows with the same answers, and for each fold seed the
//! same fold for every row.
//!
//! A model is what a record trained, apart from the fold seed and the start: its tool, its
//! `model` and `setup` lines and every flag that changes what is trained. Trees put their
//! repeats into one record (fold = repeat x folds + fold, fold seed = the first + repeat);
//! networks write one record per fold seed and start. Both become starts of one model here.

const std = @import("std");
const csv = @import("csv");
const record = @import("record");
const Pool = @import("zstrata").Pool;
const Allocator = std.mem.Allocator;

pub const no_fold: u16 = std.math.maxInt(u16);

/// One pass over the folds of one fold seed: every row predicted once, out of fold.
pub const Start = struct {
    record_id: []const u8,
    /// The prediction of the positive answer per data row.
    pred: []f32,
};

pub const SeedRuns = struct {
    seed: u64,
    starts: std.ArrayList(Start) = .empty,
};

pub const Model = struct {
    /// What the tables call it: the record's `model`, its `setup` if it has one, and the flags
    /// that tell it from another model of the same name.
    name: []const u8,
    key: []const u8,
    tool: []const u8,
    /// `flag=value` for every flag that changes what is trained, as recorded.
    args: []const []const u8,
    /// Ascending by fold seed.
    seeds: std.ArrayList(SeedRuns) = .empty,
    /// Record folders this model was read from.
    records: std.ArrayList([]const u8) = .empty,
    /// The records' own `seconds`, summed.
    seconds: f64 = 0,

    pub fn of(m: *const Model, seed: u64) ?*const SeedRuns {
        for (m.seeds.items) |*s| if (s.seed == seed) return s;
        return null;
    }
};

/// The fold of every row under one fold seed, and the record it was first read from.
pub const Folds = struct {
    seed: u64,
    of: []u16,
    from: []const u8,
};

pub const Loaded = struct {
    data: []const u8,
    sha256: []const u8,
    label: []const u8,
    n_rows: usize,
    /// The answer per data row, 0 or 1.
    truth: []f32,
    models: []Model,
    /// Ascending by fold seed.
    folds: []Folds,
};

/// Why records were refused, in words (`error.Refused`).
pub const Problem = struct {
    text: []const u8 = "",
};

pub const Error = error{Refused} || Allocator.Error;

fn refuse(arena: Allocator, problem: *Problem, comptime fmt: []const u8, args: anytype) Error {
    problem.text = try arena.print(fmt, args);
    return error.Refused;
}

/// Flags that do not change which model is trained: where things are written (base `record`),
/// the fold seed, the start, the repeats and the id column.
const not_the_model = [_][]const u8{ "fold-seed", "fold_seed", "seed", "repeats", "id-col" };

fn partOfModel(flag: []const u8) bool {
    for (record.fingerprint_ignores) |x| if (std.mem.eql(u8, x, flag)) return false;
    for (not_the_model) |x| if (std.mem.eql(u8, x, flag)) return false;
    return true;
}

fn readTable(gpa: Allocator, io: std.Io, path: []const u8) !csv.Frame {
    const pool = try Pool.init(gpa, 1);
    defer pool.deinit();
    return csv.readCsv(gpa, io, pool, path, 4 << 30);
}

fn hasRunCsv(io: std.Io, arena: Allocator, dir: []const u8) !bool {
    const path = try std.Io.Dir.path.join(arena, &.{ dir, "run.csv" });
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// The record folders in `dirs`: a folder with a run.csv is one; any other folder gives the
/// records directly inside it, by name.
pub fn recordDirs(arena: Allocator, io: std.Io, dirs: []const []const u8, problem: *Problem) Error![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (dirs) |raw| {
        const dir = if (raw.len > 1) std.mem.trimEnd(u8, raw, "/") else raw;
        if (try hasRunCsv(io, arena, dir)) {
            try out.append(arena, dir);
            continue;
        }
        var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch |e|
            return refuse(arena, problem, "{s}: cannot be opened as a folder ({t})", .{ dir, e });
        defer d.close(io);
        const first = out.items.len;
        var it = d.iterate();
        while (it.next(io) catch |e| return refuse(arena, problem, "{s}: cannot be listed ({t})", .{ dir, e })) |entry| {
            if (entry.kind != .directory) continue;
            const sub = try std.Io.Dir.path.join(arena, &.{ dir, entry.name });
            if (try hasRunCsv(io, arena, sub)) try out.append(arena, sub);
        }
        if (out.items.len == first) return refuse(arena, problem, "{s}: no run records in it (a record is a folder with a run.csv)", .{dir});
        std.mem.sort([]const u8, out.items[first..], {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
    }
    return out.items;
}

const Building = struct {
    data: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
    label: ?[]const u8 = null,
    first: []const u8 = "",
    truth: ?[]f32 = null,
    models: std.ArrayList(Model) = .empty,
    folds: std.ArrayList(Folds) = .empty,

    fn foldsFor(b: *Building, arena: Allocator, seed: u64, n: usize, from: []const u8) !*Folds {
        for (b.folds.items) |*f| if (f.seed == seed) return f;
        const of = try arena.alloc(u16, n);
        @memset(of, no_fold);
        try b.folds.append(arena, .{ .seed = seed, .of = of, .from = from });
        return &b.folds.items[b.folds.items.len - 1];
    }

    fn modelFor(b: *Building, arena: Allocator, key: []const u8, name: []const u8, tool: []const u8, args: []const []const u8) !*Model {
        for (b.models.items) |*m| if (std.mem.eql(u8, m.key, key)) return m;
        try b.models.append(arena, .{ .name = name, .key = key, .tool = tool, .args = args });
        return &b.models.items[b.models.items.len - 1];
    }
};

fn seedRuns(arena: Allocator, m: *Model, seed: u64) !*SeedRuns {
    for (m.seeds.items) |*s| if (s.seed == seed) return s;
    try m.seeds.append(arena, .{ .seed = seed });
    return &m.seeds.items[m.seeds.items.len - 1];
}

fn parseWhole(arena: Allocator, problem: *Problem, dir: []const u8, what: []const u8, s: ?[]const u8, default: u64) Error!u64 {
    const t = s orelse return default;
    return std.fmt.parseInt(u64, t, 10) catch refuse(arena, problem, "{s}: run.csv gives {s} as '{s}', not a whole number", .{ dir, what, t });
}

/// A row or fold number read as a float: whole and below `limit`, or null.
fn whole(v: f32, limit: usize) ?usize {
    if (!(v >= 0) or v != @trunc(v) or v >= @as(f32, @floatFromInt(limit))) return null;
    return @trunc(v);
}

fn addRecord(gpa: Allocator, arena: Allocator, io: std.Io, b: *Building, dir: []const u8, problem: *Problem) Error!void {
    const run_path = try std.Io.Dir.path.join(arena, &.{ dir, "run.csv" });
    var run_csv = readTable(gpa, io, run_path) catch |e| return refuse(arena, problem, "{s}: cannot be read ({t})", .{ run_path, e });
    defer run_csv.deinit();
    const ck = run_csv.columnIndex("key") orelse return refuse(arena, problem, "{s}: no key column", .{run_path});
    const cv = run_csv.columnIndex("value") orelse return refuse(arena, problem, "{s}: no value column", .{run_path});

    const tool = try arena.dupe(u8, record.field(&run_csv, "tool") orelse return refuse(arena, problem, "{s}: names no tool", .{run_path}));
    const sha = record.field(&run_csv, "data_sha256") orelse return refuse(arena, problem, "{s}: names no data_sha256", .{run_path});
    const data = record.field(&run_csv, "data") orelse return refuse(arena, problem, "{s}: names no data file", .{run_path});
    const label = record.field(&run_csv, "label") orelse record.field(&run_csv, "arg.label") orelse return refuse(arena, problem, "{s}: names no answer column", .{run_path});
    if (b.sha256) |s| {
        if (!std.mem.eql(u8, s, sha)) return refuse(arena, problem, "different data: {s} was trained on {s} (sha256 {s}), {s} on {s} (sha256 {s})", .{ b.first, b.data.?, s[0..@min(8, s.len)], dir, data, sha[0..@min(8, sha.len)] });
        if (!std.mem.eql(u8, b.label.?, label)) return refuse(arena, problem, "different answer columns: {s} has {s}, {s} has {s}", .{ b.first, b.label.?, dir, label });
    } else {
        b.sha256 = try arena.dupe(u8, sha);
        b.data = try arena.dupe(u8, data);
        b.label = try arena.dupe(u8, label);
        b.first = dir;
    }
    const seed0 = try parseWhole(arena, problem, dir, "fold_seed", record.field(&run_csv, "fold_seed"), 1);
    const n_folds = try parseWhole(arena, problem, dir, "folds", record.field(&run_csv, "folds"), 5);
    if (n_folds < 2 or n_folds >= no_fold) return refuse(arena, problem, "{s}: {d} folds", .{ dir, n_folds });

    // The model: its name, and the key that tells it from every other.
    var args: std.ArrayList([]const u8) = .empty;
    var key: std.ArrayList(u8) = .empty;
    try key.appendSlice(arena, tool);
    const model_line = record.field(&run_csv, "model") orelse "";
    const setup = record.field(&run_csv, "setup");
    try key.print(arena, "|{s}|{s}", .{ model_line, setup orelse "" });
    for (0..run_csv.n_rows) |r| {
        const k = record.text(&run_csv, ck, r) orelse continue;
        if (!std.mem.startsWith(u8, k, "arg.") or !partOfModel(k[4..])) continue;
        // A value column of numbers only is not text; such a record has no flags to tell apart.
        const v = record.text(&run_csv, cv, r) orelse "";
        const a = try arena.print("{s}={s}", .{ k[4..], v });
        try args.append(arena, a);
        try key.print(arena, "|{s}", .{a});
    }
    const short = if (model_line.len != 0) model_line else tool;
    const name = if (setup) |s| try arena.print("{s}, {s}", .{ short, s }) else try arena.dupe(u8, short);
    const m = try b.modelFor(arena, key.items, name, tool, args.items);
    try m.records.append(arena, dir);
    if (record.field(&run_csv, "seconds")) |s| m.seconds += std.fmt.parseFloat(f64, s) catch 0;

    // Its predictions: one start per repeat.
    const pred_path = try std.Io.Dir.path.join(arena, &.{ dir, "predictions.csv" });
    var p = readTable(gpa, io, pred_path) catch |e| return refuse(arena, problem, "{s}: cannot be read ({t})", .{ pred_path, e });
    defer p.deinit();
    const want = [_][]const u8{ "row", "fold", "label", "pred" };
    var col: [want.len]usize = undefined;
    for (want, &col) |w, *c| {
        c.* = p.columnIndex(w) orelse return refuse(arena, problem, "{s}: no column {s}", .{ pred_path, w });
        if (p.kinds[c.*] != .numeric) return refuse(arena, problem, "{s}: column {s} is not numbers", .{ pred_path, w });
    }
    const rows = p.values[col[0]];
    const fold = p.values[col[1]];
    const answer = p.values[col[2]];
    const pred = p.values[col[3]];
    const c_sample = p.columnIndex("sample");
    const c_output = p.columnIndex("output");

    var n: usize = 0;
    for (rows) |r| {
        const row = whole(r, 1 << 24) orelse return refuse(arena, problem, "{s}: row {d} is not a row number", .{ pred_path, r });
        n = @max(n, row + 1);
    }
    if (b.truth) |t| {
        if (t.len != n) return refuse(arena, problem, "different rows: {s} has {d} rows, {s} has {d}", .{ b.first, t.len, dir, n });
    } else {
        b.truth = try arena.alloc(f32, n);
        @memset(b.truth.?, std.math.nan(f32));
    }
    const truth = b.truth.?;

    const run_id = std.Io.Dir.path.basename(dir);
    var starts: std.ArrayList(struct { seed: u64, pred: []f32 }) = .empty;
    for (0..p.n_rows) |i| {
        if (c_sample) |cs| if (!std.mem.eql(u8, record.text(&p, cs, i) orelse "out", "out")) continue;
        if (c_output) |co| if (p.values[co][i] != 0) return refuse(arena, problem, "{s}: more than one output per row; compare reads two-class answers only for now", .{pred_path});
        const row = whole(rows[i], n).?;
        const f = whole(fold[i], 1 << 20) orelse return refuse(arena, problem, "{s}: fold {d} is not a fold number", .{ pred_path, fold[i] });
        const y = answer[i];
        if (y != 0 and y != 1) return refuse(arena, problem, "{s}: answer {d} in row {d}; compare reads two-class answers (0 or 1) only for now", .{ pred_path, y, row });
        if (std.math.isNan(truth[row])) truth[row] = y else if (truth[row] != y)
            return refuse(arena, problem, "different answers: row {d} is {d} in {s} and {d} in an earlier record", .{ row, y, dir, truth[row] });

        const seed = seed0 + f / n_folds;
        const in_seed: u16 = @intCast(f % n_folds); // below no_fold: n_folds is, checked above
        const fs = try b.foldsFor(arena, seed, n, dir);
        if (fs.of[row] == no_fold) {
            // Only the record that opened this fold seed may fill it in.
            if (fs.from.ptr != dir.ptr) return refuse(arena, problem, "different rows out of fold: row {d} (fold seed {d}) is in {s} but not in {s}", .{ row, seed, dir, fs.from });
            fs.of[row] = in_seed;
        } else if (fs.of[row] != in_seed) {
            return refuse(arena, problem, "different folds: under fold seed {d}, row {d} is in fold {d} in {s} and in fold {d} in {s}", .{ seed, row, fs.of[row], fs.from, in_seed, dir });
        }

        const st = for (starts.items) |*s| {
            if (s.seed == seed) break s;
        } else blk: {
            const fresh = try arena.alloc(f32, n);
            @memset(fresh, std.math.nan(f32));
            try starts.append(arena, .{ .seed = seed, .pred = fresh });
            break :blk &starts.items[starts.items.len - 1];
        };
        if (!std.math.isNan(st.pred[row])) return refuse(arena, problem, "{s}: row {d} predicted twice under fold seed {d}", .{ pred_path, row, seed });
        if (std.math.isNan(pred[i])) return refuse(arena, problem, "{s}: row {d} has no prediction", .{ pred_path, row });
        st.pred[row] = pred[i];
    }
    if (starts.items.len == 0) return refuse(arena, problem, "{s}: no out-of-fold predictions", .{pred_path});
    for (starts.items) |s| {
        for (s.pred, 0..) |v, row| if (std.math.isNan(v))
            return refuse(arena, problem, "{s}: row {d} is never out of fold under fold seed {d}; compare needs every row scored", .{ pred_path, row, s.seed });
        const sr = try seedRuns(arena, m, s.seed);
        try sr.starts.append(arena, .{ .record_id = run_id, .pred = s.pred });
    }
}

/// Reads every record in `dirs` (record folders, or folders of them). `arena` holds the result.
/// A refusal's reason is in `problem`.
pub fn load(gpa: Allocator, arena: Allocator, io: std.Io, dirs: []const []const u8, problem: *Problem) Error!Loaded {
    const records = try recordDirs(arena, io, dirs, problem);
    if (records.len == 0) return refuse(arena, problem, "no run records given", .{});
    var b: Building = .{};
    for (records) |dir| try addRecord(gpa, arena, io, &b, dir, problem);

    const by_seed = struct {
        fn folds(_: void, x: Folds, y: Folds) bool {
            return x.seed < y.seed;
        }
        fn runs(_: void, x: SeedRuns, y: SeedRuns) bool {
            return x.seed < y.seed;
        }
    };
    std.mem.sort(Folds, b.folds.items, {}, by_seed.folds);
    for (b.models.items) |*m| std.mem.sort(SeedRuns, m.seeds.items, {}, by_seed.runs);
    try nameApart(arena, b.models.items);
    return .{
        .data = b.data.?,
        .sha256 = b.sha256.?,
        .label = b.label.?,
        .n_rows = b.truth.?.len,
        .truth = b.truth.?,
        .models = b.models.items,
        .folds = b.folds.items,
    };
}

fn contains(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}

/// Models sharing a name get the flags that not all of them share added to it.
fn nameApart(arena: Allocator, models: []Model) !void {
    const plain = try arena.alloc([]const u8, models.len);
    for (models, plain) |m, *p| p.* = m.name;
    for (models, 0..) |*m, i| {
        var extra: std.ArrayList(u8) = .empty;
        var twins: usize = 0;
        for (m.args) |a| {
            const everywhere = for (models, 0..) |o, j| {
                if (j != i and std.mem.eql(u8, plain[j], plain[i]) and !contains(o.args, a)) break false;
            } else true;
            if (!everywhere) try extra.print(arena, "{s}{s}", .{ if (extra.items.len == 0) "" else " ", a });
        }
        for (plain, 0..) |p, j| twins += @intFromBool(j != i and std.mem.eql(u8, p, plain[i]));
        if (twins != 0 and extra.items.len != 0) m.name = try arena.print("{s} ({s})", .{ plain[i], extra.items });
    }
}

/// True when two models predicted every row the same in every start: the same model under two
/// descriptions.
pub fn samePredictions(a: *const Model, b: *const Model) bool {
    if (a.seeds.items.len != b.seeds.items.len) return false;
    for (a.seeds.items, b.seeds.items) |sa, sb| {
        if (sa.seed != sb.seed or sa.starts.items.len != sb.starts.items.len) return false;
        for (sa.starts.items, sb.starts.items) |x, y| if (!std.mem.eql(f32, x.pred, y.pred)) return false;
    }
    return true;
}

// ---- tests ----

const testing = std.testing;

/// For tests (this file's and the other compare files'): records written into a temporary
/// folder; everything is freed with its arena.
pub const Fixture = struct {
    tmp: testing.TmpDir,
    arena_state: std.heap.ArenaAllocator,
    base: []const u8,

    /// Four rows in two folds, every row out of fold once.
    pub const four_rows = seed1;

    pub fn init() !Fixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
        errdefer arena_state.deinit();
        const base = try tmp.dir.realPathFileAlloc(testing.io, ".", arena_state.allocator());
        return .{ .tmp = tmp, .arena_state = arena_state, .base = base };
    }

    pub fn deinit(f: *Fixture) void {
        f.arena_state.deinit();
        f.tmp.cleanup();
    }

    /// A file `runs/<record>/<file>` beside a record's own.
    pub fn file(f: *Fixture, record_name: []const u8, file_name: []const u8, data: []const u8) !void {
        const path = try f.arena_state.allocator().print("runs/{s}/{s}", .{ record_name, file_name });
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = path, .data = data });
    }

    pub const Row = struct { row: u32, fold: u32, label: u8, pred: f32 };

    /// One record folder `runs/<name>`; returns its path.
    pub fn record_(f: *Fixture, name: []const u8, tool: []const u8, sha: []const u8, fold_seed: u32, flags: []const [2][]const u8, rows: []const Row) ![]const u8 {
        const arena = f.arena_state.allocator();
        const sub = try arena.print("runs/{s}", .{name});
        try f.tmp.dir.createDirPath(testing.io, sub);
        var run: std.ArrayList(u8) = .empty;
        try run.print(arena, "run_id,key,value\n{0s},tool,{1s}\n{0s},data,table.csv\n{0s},data_sha256,{2s}\n{0s},label,y\n{0s},folds,2\n{0s},fold_seed,{3d}\n{0s},seconds,1.5\n", .{ name, tool, sha, fold_seed });
        for (flags) |fl| try run.print(arena, "{s},arg.{s},{s}\n", .{ name, fl[0], fl[1] });
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = try arena.print("{s}/run.csv", .{sub}), .data = run.items });
        var p: std.ArrayList(u8) = .empty;
        try p.appendSlice(arena, record.headers.predictions ++ "\n");
        for (rows) |r| try p.print(arena, "{s},{d},,{d},out,{d},0,{d},0\n", .{ name, r.row, r.fold, r.label, r.pred });
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = try arena.print("{s}/predictions.csv", .{sub}), .data = p.items });
        return std.Io.Dir.path.join(arena, &.{ f.base, sub });
    }
};

// Four rows, two folds. Fold seed 1 deals rows 0,1 | 2,3; fold seed 2 deals 0,2 | 1,3.
const seed1 = [_]Fixture.Row{ .{ .row = 0, .fold = 0, .label = 1, .pred = 0.9 }, .{ .row = 1, .fold = 0, .label = 0, .pred = 0.2 }, .{ .row = 2, .fold = 1, .label = 1, .pred = 0.4 }, .{ .row = 3, .fold = 1, .label = 0, .pred = 0.1 } };
// A trees record: both fold seeds in one, the second as folds 2 and 3.
const both_seeds = seed1 ++ [_]Fixture.Row{ .{ .row = 0, .fold = 2, .label = 1, .pred = 0.8 }, .{ .row = 2, .fold = 2, .label = 1, .pred = 0.7 }, .{ .row = 1, .fold = 3, .label = 0, .pred = 0.6 }, .{ .row = 3, .fold = 3, .label = 0, .pred = 0.3 } };

test "records become models, fold seeds and starts; a trees record's repeats are fold seeds" {
    var f = try Fixture.init();
    defer f.deinit();
    const arena = f.arena_state.allocator();
    _ = try f.record_("a-trees", "trees", "aa", 1, &.{ .{ "algo", "gbdt" }, .{ "repeats", "2" } }, &both_seeds);
    // Two starts of one network under fold seed 1: the seed flag is not part of the model.
    _ = try f.record_("b-net-1", "net", "aa", 1, &.{ .{ "seed", "1" }, .{ "bins", "0" } }, &seed1);
    _ = try f.record_("c-net-2", "net", "aa", 1, &.{ .{ "seed", "2" }, .{ "bins", "0" } }, &seed1);
    // The same tool with another setting is another model, named apart by that setting.
    _ = try f.record_("d-net-bins", "net", "aa", 1, &.{ .{ "seed", "1" }, .{ "bins", "8" } }, &seed1);

    var problem: Problem = .{};
    const runs = try std.Io.Dir.path.join(arena, &.{ f.base, "runs" });
    const l = try load(testing.allocator, arena, testing.io, &.{runs}, &problem);
    try testing.expectEqual(4, l.n_rows);
    try testing.expectEqualSlices(f32, &.{ 1, 0, 1, 0 }, l.truth);
    try testing.expectEqual(3, l.models.len);
    try testing.expectEqual(2, l.folds.len);
    try testing.expectEqualSlices(u16, &.{ 0, 1, 0, 1 }, l.folds[1].of);

    const trees = l.models[0];
    try testing.expectEqualStrings("trees", trees.name);
    try testing.expectEqual(2, trees.seeds.items.len);
    try testing.expectEqualSlices(f32, &.{ 0.8, 0.6, 0.7, 0.3 }, trees.of(2).?.starts.items[0].pred);
    const net = l.models[1];
    try testing.expectEqualStrings("net (bins=0)", net.name);
    try testing.expectEqual(1, net.seeds.items.len);
    try testing.expectEqual(2, net.of(1).?.starts.items.len);
    try testing.expectEqual(3.0, net.seconds);
    try testing.expectEqualStrings("net (bins=8)", l.models[2].name);
    try testing.expect(samePredictions(&l.models[1], &l.models[1]));
    try testing.expect(!samePredictions(&l.models[0], &l.models[1]));
}

fn expectRefused(f: *Fixture, dirs: []const []const u8, part: []const u8) !void {
    var problem: Problem = .{};
    try testing.expectError(error.Refused, load(testing.allocator, f.arena_state.allocator(), testing.io, dirs, &problem));
    if (std.mem.find(u8, problem.text, part) == null) {
        std.log.err("refused for another reason: {s}", .{problem.text});
        return error.TestUnexpectedResult;
    }
}

test "records of another table, another fold, other answers or missing rows are refused" {
    var f = try Fixture.init();
    defer f.deinit();
    const good = try f.record_("good", "trees", "aa", 1, &.{}, &seed1);

    const other_data = try f.record_("other-data", "net", "bb", 1, &.{}, &seed1);
    try expectRefused(&f, &.{ good, other_data }, "different data");

    var moved = seed1;
    moved[1].fold = 1; // one row dealt into the other fold
    moved[2].fold = 0;
    const other_fold = try f.record_("other-fold", "net", "aa", 1, &.{}, &moved);
    try expectRefused(&f, &.{ good, other_fold }, "different folds");

    var flipped = seed1;
    flipped[3].label = 1;
    const other_answer = try f.record_("other-answer", "net", "aa", 1, &.{}, &flipped);
    try expectRefused(&f, &.{ good, other_answer }, "different answers");

    const short = try f.record_("short", "net", "aa", 1, &.{}, seed1[0..3]);
    try expectRefused(&f, &.{ good, short }, "different rows");
    const gap = try f.record_("gap", "net", "aa", 1, &.{}, &.{ seed1[0], seed1[1], seed1[3] });
    try expectRefused(&f, &.{ good, gap }, "never out of fold");

    try expectRefused(&f, &.{f.base}, "no run records");
}
