// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A table with text, numbers and empty fields → the numbers a network
//! reads (docs/PLAN.md E1, E2). The encoding is fitted on the training rows
//! and saved in the model file, so every later table is read exactly as
//! the training one was.
//!
//!   a number column   one input: the value minus the training mean, over
//!                     the training spread. If training had empty fields,
//!                     one more input: 1 when the field is empty (the value
//!                     input is then 0, the mean). With bins, one more
//!                     input per bin, 1 for the bin the value falls in.
//!   a text column     one input per value seen in training, 1 for the
//!                     row's value; and one last input that is 1 when the
//!                     field is empty or holds a value training never saw.
//!   the answer        one output per class (softmax), or the number (mse).
//!
//! Nothing here judges a column: an identifier or a name goes in like any
//! other unless the caller drops it. The table itself is read by zarbor's
//! reader (quotes, empty fields, text or number per column).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zarbor = @import("zarbor");

pub const Frame = zarbor.csv.Frame;

pub const Options = struct {
    /// The column that holds the answer.
    label: []const u8,
    /// Columns left out.
    drop: []const []const u8 = &.{},
    /// Bins per number column (0 or 1: none). Cut so each holds about the
    /// same number of training rows.
    bins: u32 = 0,
    /// A text column with more values than this is left out and named in
    /// `Table.left_out`.
    max_levels: u32 = 65_000,
    /// The answer is one of a set of classes (else a number).
    classes: bool = true,
};

pub const Number = struct {
    mean: f32,
    /// The training spread (standard deviation; 1 for a constant column).
    scale: f32,
    /// Training had empty fields: an input says so.
    flag: bool,
    /// Bin boundaries, ascending; a value v is in bin i when edges[i-1] <= v
    /// < edges[i]. Empty: no bins.
    edges: []f32,
};

pub const Column = struct {
    name: []u8,
    what: union(enum) {
        number: Number,
        /// The values seen in training, in the order they first appeared.
        text: [][]u8,
    },

    pub fn width(c: Column) u32 {
        return switch (c.what) {
            .number => |n| 1 + @as(u32, @intFromBool(n.flag)) + @as(u32, @intCast(if (n.edges.len == 0) 0 else n.edges.len + 1)),
            .text => |levels| @intCast(levels.len + 1),
        };
    }

    fn deinit(c: *Column, gpa: Allocator) void {
        gpa.free(c.name);
        switch (c.what) {
            .number => |n| gpa.free(n.edges),
            .text => |levels| freeStrings(gpa, levels),
        }
    }
};

fn freeStrings(gpa: Allocator, list: [][]u8) void {
    for (list) |s| gpa.free(s);
    gpa.free(list);
}

pub const Error = error{ NoLabelColumn, MissingColumn, ColumnKindChanged, UnknownClass, OneClass, NoRows } || Allocator.Error;

pub const Table = struct {
    columns: []Column,
    label: []u8,
    /// The answer column was text when fitted (else numbers).
    label_text: bool,
    /// The classes of the answer, as written in the file; empty: a number.
    classes: [][]u8,
    /// Text columns left out for having more than `max_levels` values. Not
    /// saved with the model.
    left_out: [][]u8 = &.{},

    pub fn deinit(t: *Table, gpa: Allocator) void {
        for (t.columns) |*c| c.deinit(gpa);
        gpa.free(t.columns);
        gpa.free(t.label);
        freeStrings(gpa, t.classes);
        freeStrings(gpa, t.left_out);
        t.* = undefined;
    }

    /// Network inputs per row.
    pub fn width(t: *const Table) u32 {
        var w: u32 = 0;
        for (t.columns) |c| w += c.width();
        return w;
    }

    /// Network outputs per row.
    pub fn outputs(t: *const Table) u32 {
        return if (t.classes.len == 0) 1 else @intCast(t.classes.len);
    }

    /// Fits the encoding on `rows` of `f` (row numbers). Caller deinits.
    pub fn fit(gpa: Allocator, f: *const Frame, rows: []const u32, opt: Options) Error!Table {
        if (rows.len == 0) return error.NoRows;
        const label_col = f.columnIndex(opt.label) orelse return error.NoLabelColumn;
        var columns: std.ArrayList(Column) = .empty;
        errdefer {
            for (columns.items) |*c| c.deinit(gpa);
            columns.deinit(gpa);
        }
        var left_out: std.ArrayList([]u8) = .empty;
        errdefer {
            for (left_out.items) |s| gpa.free(s);
            left_out.deinit(gpa);
        }
        cols: for (f.names, 0..) |name, c| {
            if (c == label_col) continue;
            for (opt.drop) |d| if (std.mem.eql(u8, d, name)) continue :cols;
            const values = f.values[c];
            switch (f.kinds[c]) {
                .numeric => {
                    const number = try fitNumber(gpa, values, rows, opt.bins);
                    errdefer gpa.free(number.edges);
                    const own = try gpa.dupe(u8, name);
                    errdefer gpa.free(own);
                    try columns.append(gpa, .{ .name = own, .what = .{ .number = number } });
                },
                .categorical => {
                    const levels = try levelsSeen(gpa, f.levels[c], values, rows);
                    if (levels.len > opt.max_levels) {
                        freeStrings(gpa, levels);
                        const own = try gpa.dupe(u8, name);
                        errdefer gpa.free(own);
                        try left_out.append(gpa, own);
                        continue;
                    }
                    errdefer freeStrings(gpa, levels);
                    const own = try gpa.dupe(u8, name);
                    errdefer gpa.free(own);
                    try columns.append(gpa, .{ .name = own, .what = .{ .text = levels } });
                },
            }
        }
        const label_text = f.kinds[label_col] == .categorical;
        var classes: [][]u8 = &.{};
        errdefer freeStrings(gpa, classes);
        if (opt.classes) {
            classes = if (label_text)
                try levelsSeen(gpa, f.levels[label_col], f.values[label_col], rows)
            else
                try numbersSeen(gpa, f.values[label_col], rows);
            if (classes.len < 2) return error.OneClass;
        }
        const label = try gpa.dupe(u8, opt.label);
        errdefer gpa.free(label);
        const cols = try columns.toOwnedSlice(gpa);
        errdefer gpa.free(cols);
        return .{ .columns = cols, .label = label, .label_text = label_text, .classes = classes, .left_out = try left_out.toOwnedSlice(gpa) };
    }

    /// The inputs of `rows` of `f`: `x` is rows.len × width(). Columns are
    /// found by name, so their order in `f` does not matter and extra
    /// columns are ignored.
    pub fn apply(t: *const Table, gpa: Allocator, f: *const Frame, rows: []const u32, x: []f32) Error!void {
        const w = t.width();
        std.debug.assert(x.len == rows.len * w);
        @memset(x, 0);
        var at: usize = 0;
        for (t.columns) |col| {
            const c = f.columnIndex(col.name) orelse return error.MissingColumn;
            const values = f.values[c];
            switch (col.what) {
                .number => |n| {
                    if (f.kinds[c] != .numeric) return error.ColumnKindChanged;
                    const flag_at = at + 1;
                    const bins_at = flag_at + @intFromBool(n.flag);
                    for (rows, 0..) |row, i| {
                        const v = values[row];
                        const o = x[i * w ..][0..w];
                        if (std.math.isNan(v)) {
                            if (n.flag) o[flag_at] = 1;
                            continue;
                        }
                        o[at] = (v - n.mean) / n.scale;
                        if (n.edges.len > 0) o[bins_at + binOf(n.edges, v)] = 1;
                    }
                },
                .text => |levels| {
                    if (f.kinds[c] != .categorical) return error.ColumnKindChanged;
                    // This table's own numbering of the values → ours.
                    const to = try matchLevels(gpa, f.levels[c], levels);
                    defer gpa.free(to);
                    for (rows, 0..) |row, i| {
                        const v = values[row];
                        const slot = if (std.math.isNan(v)) levels.len else to[levelId(v)];
                        x[i * w + at + slot] = 1;
                    }
                },
            }
            at += col.width();
        }
    }

    /// The answers of `rows` of `f`: `y` is rows.len × outputs(), one 1 per
    /// row for classes. A class the encoding never saw is an error.
    pub fn targets(t: *const Table, gpa: Allocator, f: *const Frame, rows: []const u32, y: []f32) Error!void {
        const n_out = t.outputs();
        std.debug.assert(y.len == rows.len * n_out);
        const c = f.columnIndex(t.label) orelse return error.NoLabelColumn;
        if ((f.kinds[c] == .categorical) != t.label_text) return error.ColumnKindChanged;
        const values = f.values[c];
        if (t.classes.len == 0) {
            for (rows, y) |row, *o| o.* = values[row];
            return;
        }
        @memset(y, 0);
        if (t.label_text) {
            const to = try matchLevels(gpa, f.levels[c], t.classes);
            defer gpa.free(to);
            for (rows, 0..) |row, i| {
                const v = values[row];
                if (std.math.isNan(v) or to[levelId(v)] == t.classes.len) return error.UnknownClass;
                y[i * n_out + to[levelId(v)]] = 1;
            }
            return;
        }
        var as_number: [64]f32 = undefined;
        const known = as_number[0..@min(as_number.len, t.classes.len)];
        for (known, t.classes[0..known.len]) |*k, text| k.* = std.fmt.parseFloat(f32, text) catch std.math.nan(f32);
        for (rows, 0..) |row, i| {
            const k = std.mem.findScalar(f32, known, values[row]) orelse return error.UnknownClass;
            y[i * n_out + k] = 1;
        }
    }

    /// Whether `f` holds the answer column.
    pub fn hasAnswers(t: *const Table, f: *const Frame) bool {
        return f.columnIndex(t.label) != null;
    }

    /// What each input is, for reading a trained network: "Sex=male",
    /// "Age", "Age empty", "Age bin 2", "Embarked other". Caller frees
    /// (`freeNames`).
    pub fn inputNames(t: *const Table, gpa: Allocator) Allocator.Error![][]u8 {
        var names: std.ArrayList([]u8) = .empty;
        errdefer {
            for (names.items) |s| gpa.free(s);
            names.deinit(gpa);
        }
        for (t.columns) |col| switch (col.what) {
            .number => |n| {
                try names.append(gpa, try gpa.dupe(u8, col.name));
                if (n.flag) try names.append(gpa, try gpa.print("{s} empty", .{col.name}));
                if (n.edges.len > 0) for (0..n.edges.len + 1) |b| try names.append(gpa, try gpa.print("{s} bin {d}", .{ col.name, b }));
            },
            .text => |levels| {
                for (levels) |l| try names.append(gpa, try gpa.print("{s}={s}", .{ col.name, l }));
                try names.append(gpa, try gpa.print("{s} other", .{col.name}));
            },
        };
        return names.toOwnedSlice(gpa);
    }

    pub const freeNames = freeStrings;

    // ---- in the model file ---------------------------------------------------

    /// Appends the encoding to `out` (little-endian; strings as a length
    /// and the bytes).
    pub fn write(t: *const Table, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        try putInt(gpa, out, @intCast(t.columns.len));
        for (t.columns) |col| {
            try putText(gpa, out, col.name);
            switch (col.what) {
                .number => |n| {
                    try putInt(gpa, out, 0);
                    try putInt(gpa, out, @bitCast(n.mean));
                    try putInt(gpa, out, @bitCast(n.scale));
                    try putInt(gpa, out, @intFromBool(n.flag));
                    try putInt(gpa, out, @intCast(n.edges.len));
                    for (n.edges) |e| try putInt(gpa, out, @bitCast(e));
                },
                .text => |levels| {
                    try putInt(gpa, out, 1);
                    try putTexts(gpa, out, levels);
                },
            }
        }
        try putText(gpa, out, t.label);
        try putInt(gpa, out, @intFromBool(t.label_text));
        try putTexts(gpa, out, t.classes);
    }

    pub const ReadError = error{ Truncated, BadSpec } || Allocator.Error;

    /// The encoding at `bytes[at.*..]`, moving `at` past it. Caller deinits.
    pub fn read(gpa: Allocator, bytes: []const u8, at: *usize) ReadError!Table {
        const n_cols = try getInt(bytes, at);
        if (n_cols > 1 << 20) return error.BadSpec;
        var columns: std.ArrayList(Column) = .empty;
        errdefer {
            for (columns.items) |*c| c.deinit(gpa);
            columns.deinit(gpa);
        }
        for (0..n_cols) |_| {
            const name = try getText(gpa, bytes, at);
            errdefer gpa.free(name);
            switch (try getInt(bytes, at)) {
                0 => {
                    const mean: f32 = @bitCast(try getInt(bytes, at));
                    const scale: f32 = @bitCast(try getInt(bytes, at));
                    const flag = try getInt(bytes, at);
                    const n_edges = try getInt(bytes, at);
                    if (flag > 1 or !(scale > 0)) return error.BadSpec;
                    if (n_edges > (bytes.len - at.*) / 4) return error.Truncated;
                    const edges = try gpa.alloc(f32, n_edges);
                    errdefer gpa.free(edges);
                    for (edges) |*e| e.* = @bitCast(try getInt(bytes, at));
                    try columns.append(gpa, .{ .name = name, .what = .{ .number = .{ .mean = mean, .scale = scale, .flag = flag == 1, .edges = edges } } });
                },
                1 => {
                    const levels = try getTexts(gpa, bytes, at);
                    errdefer freeStrings(gpa, levels);
                    try columns.append(gpa, .{ .name = name, .what = .{ .text = levels } });
                },
                else => return error.BadSpec,
            }
        }
        const label = try getText(gpa, bytes, at);
        errdefer gpa.free(label);
        const label_text = try getInt(bytes, at);
        if (label_text > 1) return error.BadSpec;
        const classes = try getTexts(gpa, bytes, at);
        errdefer freeStrings(gpa, classes);
        if (classes.len == 1) return error.BadSpec;
        return .{ .columns = try columns.toOwnedSlice(gpa), .label = label, .label_text = label_text == 1, .classes = classes };
    }
};

// ---- fitting one column ----------------------------------------------------

fn fitNumber(gpa: Allocator, values: []const f32, rows: []const u32, bins: u32) Allocator.Error!Number {
    var present: std.ArrayList(f32) = .empty;
    defer present.deinit(gpa);
    try present.ensureTotalCapacity(gpa, rows.len);
    var sum: f64 = 0;
    for (rows) |row| {
        const v = values[row];
        if (std.math.isNan(v)) continue;
        present.appendAssumeCapacity(v);
        sum += v;
    }
    const n: f64 = @floatFromInt(present.items.len);
    const mean: f64 = if (present.items.len == 0) 0 else sum / n;
    var squares: f64 = 0;
    for (present.items) |v| squares += (v - mean) * (v - mean);
    const spread = if (present.items.len == 0) 0 else @sqrt(squares / n);
    var edges: std.ArrayList(f32) = .empty;
    errdefer edges.deinit(gpa);
    if (bins > 1 and present.items.len > 0) {
        std.mem.sort(f32, present.items, {}, std.sort.asc(f32));
        // A boundary at each equal share of the rows; equal neighbours make
        // one boundary, so a column with few values gets few bins.
        for (1..bins) |b| {
            const e = present.items[b * present.items.len / bins];
            if (e == present.items[0]) continue;
            if (edges.items.len > 0 and edges.items[edges.items.len - 1] == e) continue;
            try edges.append(gpa, e);
        }
    }
    return .{
        .mean = @floatCast(mean),
        .scale = if (spread > 0) @floatCast(spread) else 1,
        .flag = present.items.len < rows.len,
        .edges = try edges.toOwnedSlice(gpa),
    };
}

/// A text column's value in a frame is its number in the frame's list of
/// values, stored as a float.
fn levelId(v: f32) usize {
    return @trunc(v);
}

/// The bin of `v`: how many boundaries are at or below it.
fn binOf(edges: []const f32, v: f32) usize {
    var b: usize = 0;
    while (b < edges.len and edges[b] <= v) b += 1;
    return b;
}

/// The values of a text column that `rows` hold, in the frame's order of
/// first appearance. Caller frees (`freeStrings`).
fn levelsSeen(gpa: Allocator, levels: []const []u8, values: []const f32, rows: []const u32) Allocator.Error![][]u8 {
    const seen = try gpa.alloc(bool, levels.len);
    defer gpa.free(seen);
    @memset(seen, false);
    for (rows) |row| {
        const v = values[row];
        if (!std.math.isNan(v)) seen[levelId(v)] = true;
    }
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |s| gpa.free(s);
        out.deinit(gpa);
    }
    for (levels, seen) |l, s| if (s) {
        const own = try gpa.dupe(u8, l);
        errdefer gpa.free(own);
        try out.append(gpa, own);
    };
    return out.toOwnedSlice(gpa);
}

/// The distinct numbers `rows` hold, ascending, as text. Caller frees.
fn numbersSeen(gpa: Allocator, values: []const f32, rows: []const u32) Allocator.Error![][]u8 {
    var present: std.ArrayList(f32) = .empty;
    defer present.deinit(gpa);
    for (rows) |row| if (!std.math.isNan(values[row])) try present.append(gpa, values[row]);
    std.mem.sort(f32, present.items, {}, std.sort.asc(f32));
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |s| gpa.free(s);
        out.deinit(gpa);
    }
    var last: f32 = std.math.nan(f32);
    for (present.items) |v| {
        if (v == last) continue;
        last = v;
        const text = try gpa.print("{d}", .{v});
        errdefer gpa.free(text);
        try out.append(gpa, text);
    }
    return out.toOwnedSlice(gpa);
}

/// For each of `theirs`, its place in `ours`, or ours.len when it is not
/// there. Caller frees.
fn matchLevels(gpa: Allocator, theirs: []const []u8, ours: []const []u8) Allocator.Error![]usize {
    var index: std.StringHashMapUnmanaged(usize) = .empty;
    defer index.deinit(gpa);
    try index.ensureTotalCapacity(gpa, @intCast(ours.len));
    for (ours, 0..) |l, i| index.putAssumeCapacity(l, i);
    const to = try gpa.alloc(usize, theirs.len);
    for (theirs, to) |l, *slot| slot.* = index.get(l) orelse ours.len;
    return to;
}

// ---- bytes -----------------------------------------------------------------

fn putInt(gpa: Allocator, out: *std.ArrayList(u8), v: u32) Allocator.Error!void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try out.appendSlice(gpa, &b);
}

fn putText(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try putInt(gpa, out, @intCast(s.len));
    try out.appendSlice(gpa, s);
}

fn putTexts(gpa: Allocator, out: *std.ArrayList(u8), list: []const []u8) Allocator.Error!void {
    try putInt(gpa, out, @intCast(list.len));
    for (list) |s| try putText(gpa, out, s);
}

fn getInt(bytes: []const u8, at: *usize) error{Truncated}!u32 {
    if (bytes.len - at.* < 4) return error.Truncated;
    const v = std.mem.readInt(u32, bytes[at.*..][0..4], .little);
    at.* += 4;
    return v;
}

fn getText(gpa: Allocator, bytes: []const u8, at: *usize) Table.ReadError![]u8 {
    const len = try getInt(bytes, at);
    if (len > bytes.len - at.*) return error.Truncated;
    const s = try gpa.dupe(u8, bytes[at.*..][0..len]);
    at.* += len;
    return s;
}

fn getTexts(gpa: Allocator, bytes: []const u8, at: *usize) Table.ReadError![][]u8 {
    const n = try getInt(bytes, at);
    // Every string takes at least its length word.
    if (n > (bytes.len - at.*) / 4) return error.Truncated;
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |s| gpa.free(s);
        out.deinit(gpa);
    }
    for (0..n) |_| {
        const s = try getText(gpa, bytes, at);
        errdefer gpa.free(s);
        try out.append(gpa, s);
    }
    return out.toOwnedSlice(gpa);
}

// ---- reading a file --------------------------------------------------------

/// Reads a CSV table with zarbor's reader. With `like`, each column that
/// encoding knows is read as the kind it had in training, so a file where
/// a text column happens to hold only numbers is not read differently.
/// Caller deinits the frame.
pub fn readFile(gpa: Allocator, io: std.Io, path: []const u8, like: ?*const Table) !Frame {
    const pool = try zarbor.pool.Pool.init(gpa, 1);
    defer pool.deinit();
    const max_bytes = 4 << 30;
    const t = like orelse return zarbor.csv.readCsv(gpa, io, pool, path, max_bytes);
    const names = try gpa.alloc([]const u8, t.columns.len + 1);
    defer gpa.free(names);
    const kinds = try gpa.alloc(zarbor.csv.ColumnKind, t.columns.len + 1);
    defer gpa.free(kinds);
    for (t.columns, 0..) |col, i| {
        names[i] = col.name;
        kinds[i] = if (col.what == .text) .categorical else .numeric;
    }
    names[t.columns.len] = t.label;
    kinds[t.columns.len] = if (t.label_text) .categorical else .numeric;
    return zarbor.csv.readCsvHinted(gpa, io, pool, path, max_bytes, .{ .names = names, .kinds = kinds });
}

/// 0, 1, ... n-1.
pub fn allRows(gpa: Allocator, n: usize) Allocator.Error![]u32 {
    const rows = try gpa.alloc(u32, n);
    for (rows, 0..) |*r, i| r.* = @intCast(i);
    return rows;
}

/// A fold for every row, dealt as zarbor's `cv` deals them (each class
/// separately, seed 1 there), so a network and the trees can be scored on
/// the same parts. `class` is each row's class number. Caller frees.
pub fn folds(gpa: Allocator, class: []const f32, n_folds: u32, seed: u64) ![]u32 {
    return zarbor.cv.assignFolds(gpa, class, n_folds, seed, true);
}

// ---- tests -----------------------------------------------------------------

const testing = std.testing;

/// A frame from literal columns (the test owns nothing: arena).
fn testFrame(a: Allocator, names: []const []const u8, kinds: []const zarbor.csv.ColumnKind, values: []const []const f32, levels: []const []const []const u8) !Frame {
    const n = try a.alloc([]u8, names.len);
    const v = try a.alloc([]f32, names.len);
    const l = try a.alloc([][]u8, names.len);
    for (names, 0..) |name, c| {
        n[c] = try a.dupe(u8, name);
        v[c] = try a.dupe(f32, values[c]);
        l[c] = try a.alloc([]u8, levels[c].len);
        for (levels[c], 0..) |s, i| l[c][i] = try a.dupe(u8, s);
    }
    return .{ .gpa = a, .n_rows = values[0].len, .names = n, .kinds = try a.dupe(zarbor.csv.ColumnKind, kinds), .values = v, .levels = l };
}

const nan = std.math.nan(f32);

test "a number becomes value, empty flag and bin; text becomes one input per value" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // age: 10, 20, empty, 30; port: S, C, S, empty; answer: no, yes, no, yes.
    const f = try testFrame(a, &.{ "age", "port", "ok" }, &.{ .numeric, .categorical, .categorical }, &.{
        &.{ 10, 20, nan, 30 }, &.{ 0, 1, 0, nan }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{ "no", "yes" } });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2, 3 }, .{ .label = "ok", .bins = 3 });
    defer t.deinit(testing.allocator);

    // age: value, empty, three bins (boundaries 20 and 30); port: S, C, other.
    try testing.expectEqual(8, t.width());
    try testing.expectEqual(2, t.outputs());
    const age = t.columns[0].what.number;
    try testing.expectApproxEqAbs(20, age.mean, 1e-6);
    try testing.expectApproxEqAbs(@sqrt(200.0 / 3.0), age.scale, 1e-5);
    try testing.expect(age.flag);
    try testing.expectEqualSlices(f32, &.{ 20, 30 }, age.edges);

    var x: [4 * 8]f32 = undefined;
    try t.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x);
    const s = age.scale;
    try testing.expectEqualSlices(f32, &.{ -10 / s, 0, 1, 0, 0, 1, 0, 0 }, x[0..8]); // 10, S
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 1, 0, 0, 1, 0 }, x[8..16]); // 20, C
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0, 0, 1, 0, 0 }, x[16..24]); // empty, S
    try testing.expectEqualSlices(f32, &.{ 10 / s, 0, 0, 0, 1, 0, 0, 1 }, x[24..32]); // 30, empty

    var y: [8]f32 = undefined;
    try t.targets(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &y);
    try testing.expectEqualSlices(f32, &.{ 1, 0, 0, 1, 1, 0, 0, 1 }, &y);

    const names = try t.inputNames(testing.allocator);
    defer Table.freeNames(testing.allocator, names);
    try testing.expectEqualStrings("age empty", names[1]);
    try testing.expectEqualStrings("age bin 2", names[4]);
    try testing.expectEqualStrings("port=C", names[6]);
    try testing.expectEqualStrings("port other", names[7]);
}

test "another table is read by names and values, not by position: unseen and empty land on 'other'" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const train = try testFrame(a, &.{ "ok", "port", "fare" }, &.{ .numeric, .categorical, .numeric }, &.{
        &.{ 0, 1, 1 }, &.{ 0, 1, 0 }, &.{ 1, 2, 3 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{} });
    var t = try Table.fit(testing.allocator, &train, &.{ 0, 1, 2 }, .{ .label = "ok" });
    defer t.deinit(testing.allocator);
    // No empty fare in training: no flag input. Inputs: S, C, other, fare.
    try testing.expectEqual(4, t.width());

    // Columns in another order, an extra column, the values numbered differently (Q, C, S),
    // one value training never saw (Q), an empty port and an empty fare.
    const later = try testFrame(a, &.{ "fare", "extra", "port" }, &.{ .numeric, .numeric, .categorical }, &.{
        &.{ 2, nan, 3 }, &.{ 9, 9, 9 }, &.{ 0, 1, nan },
    }, &.{ &.{}, &.{}, &.{ "Q", "C", "S" } });
    var x: [12]f32 = undefined;
    try t.apply(testing.allocator, &later, &.{ 0, 1, 2 }, &x);
    const s = t.columns[1].what.number.scale;
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 0 }, x[0..4]); // Q: other; fare 2 is the mean
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0 }, x[4..8]); // C; empty fare: the mean
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 1 / s }, x[8..12]); // empty port: other
    try testing.expect(!t.hasAnswers(&later));

    // The same rows twice give the same inputs.
    var again: [12]f32 = undefined;
    try t.apply(testing.allocator, &later, &.{ 0, 1, 2 }, &again);
    try testing.expectEqualSlices(f32, &x, &again);

    // A missing column and a column that changed kind are refused.
    const lacking = try testFrame(a, &.{"fare"}, &.{.numeric}, &.{&.{1}}, &.{&.{}});
    try testing.expectError(error.MissingColumn, t.apply(testing.allocator, &lacking, &.{0}, x[0..4]));
    const changed = try testFrame(a, &.{ "fare", "port" }, &.{ .numeric, .numeric }, &.{ &.{1}, &.{1} }, &.{ &.{}, &.{} });
    try testing.expectError(error.ColumnKindChanged, t.apply(testing.allocator, &changed, &.{0}, x[0..4]));
}

test "fitting uses only the given rows; dropped and too-wide columns stay out" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const f = try testFrame(a, &.{ "id", "name", "port", "y" }, &.{ .numeric, .categorical, .categorical, .numeric }, &.{
        &.{ 1, 2, 3, 4 }, &.{ 0, 1, 2, 3 }, &.{ 0, 0, 1, 2 }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "a", "b", "c", "d" }, &.{ "S", "C", "Q" }, &.{} });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2 }, .{ .label = "y", .drop = &.{"id"}, .max_levels = 2 });
    defer t.deinit(testing.allocator);
    try testing.expectEqual(1, t.columns.len);
    try testing.expectEqualStrings("port", t.columns[0].name);
    // Q is only in row 3, which was not given.
    try testing.expectEqual(2, t.columns[0].what.text.len);
    try testing.expectEqual(1, t.left_out.len);
    try testing.expectEqualStrings("name", t.left_out[0]);
    try testing.expectEqualStrings("0", t.classes[0]);
    try testing.expectEqualStrings("1", t.classes[1]);
    try testing.expectError(error.OneClass, Table.fit(testing.allocator, &f, &.{ 0, 2 }, .{ .label = "y" }));
    try testing.expectError(error.NoLabelColumn, Table.fit(testing.allocator, &f, &.{0}, .{ .label = "z" }));
}

test "the encoding survives writing and reading; a cut-short one is refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const f = try testFrame(a, &.{ "age", "port", "ok" }, &.{ .numeric, .categorical, .categorical }, &.{
        &.{ 10, 20, nan, 30 }, &.{ 0, 1, 0, nan }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{ "no", "yes" } });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2, 3 }, .{ .label = "ok", .bins = 3 });
    defer t.deinit(testing.allocator);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(testing.allocator);
    try t.write(testing.allocator, &bytes);

    var at: usize = 0;
    var back = try Table.read(testing.allocator, bytes.items, &at);
    defer back.deinit(testing.allocator);
    try testing.expectEqual(bytes.items.len, at);
    var x: [32]f32 = undefined;
    var x_back: [32]f32 = undefined;
    try t.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x);
    try back.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x_back);
    try testing.expectEqualSlices(f32, &x, &x_back);
    try testing.expectEqualStrings("yes", back.classes[1]);
    try testing.expect(back.label_text);

    for (0..bytes.items.len) |cut| {
        var from: usize = 0;
        try testing.expectError(error.Truncated, Table.read(testing.allocator, bytes.items[0..cut], &from));
    }
}
